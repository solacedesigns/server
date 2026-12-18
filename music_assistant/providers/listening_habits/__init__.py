"""
Push every play to a self-hosted Listening Habits log.

This is the in-process successor to an AppDaemon app that watched Home
Assistant's `media_player.*` entities and pushed from outside. Moving it
inside Music Assistant removes the three workarounds that approach needed:

- No artwork settle delay. HA updates `media_title` before it finishes
  resolving the artwork proxy URL, so reading the entity on a track change
  reliably caught the *previous* track's cover; the app slept 3 seconds and
  re-read to dodge that. `MEDIA_ITEM_PLAYED` carries an already-resolved
  `image_url`, so there is nothing to wait for.
- No second WebSocket connection per track for audio quality.
- No parsing a provider out of a media_content_id: `StreamDetails.provider`
  says outright which service the audio came from.

What it deliberately does not reuse is `ScrobblerHelper`. That helper catches
a submission failure, logs it, and moves on -- the play is gone. Losing plays
is the one thing this log will not do, so the event handling is written here
against a durable on-disk backlog instead.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

from aiohttp import ClientTimeout
from music_assistant_models.config_entries import ConfigEntry, ConfigValueOption
from music_assistant_models.enums import (
    ConfigEntryType,
    EventType,
    ImageType,
    MediaType,
    PlaybackState,
    ProviderFeature,
    ProviderIconVariant,
)
from music_assistant_models.media_items import MediaItemImage
from music_assistant_models.streamdetails import StreamMetadata

from music_assistant.controllers.streams.constants import (
    STREAMDETAILS_INBAND_TITLE_HANDOFF_KEY,
    STREAMDETAILS_INBAND_TITLE_KEY,
)
from music_assistant.helpers.datetime import utc
from music_assistant.helpers.scrobbler import (
    CONF_SCROBBLE_PLAYERS,
    ScrobblerConfig,
    create_scrobble_players_config_entry,
)
from music_assistant.models.plugin import PluginProvider

from .helpers import (
    DurableQueue,
    QualityCache,
    api_root,
    device_type_from_model,
    guess_device_type_and_room,
    match_play,
    named_show,
    on_air_station_slug,
    on_air_url,
    station_play_client_ref,
    station_playlist_url,
)
from .song_logging import SONG_LOG_THRESHOLD_S, SongListen
from .vinyl_display import VinylDisplayBridge
from .weather import snapshot_from_hass_state, snapshot_from_open_meteo

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from music_assistant_models.config_entries import ProviderConfig
    from music_assistant_models.event import MassEvent
    from music_assistant_models.playback_progress_report import MediaItemPlaybackProgressReport
    from music_assistant_models.provider import ProviderManifest
    from music_assistant_models.queue_item import QueueItem
    from music_assistant_models.streamdetails import StreamDetails

    from music_assistant.mass import MusicAssistant
    from music_assistant.models import ProviderInstanceType
    from music_assistant.providers.hass import HomeAssistantProvider

CONF_ENDPOINT = "endpoint"
CONF_TOKEN = "_token"  # noqa: S105 - configuration key
CONF_HOME_PLACE = "home_place_name"
CONF_WEATHER_ENTITY = "weather_entity"
CONF_EXCLUDED_PLAYERS = "exclude_players"

# How often the backlog is retried regardless of new plays, so a queue that
# built up overnight still drains even if nothing plays for a while.
RETRY_INTERVAL_S = 300
PUSH_TIMEOUT_S = 15
WEATHER_FRESH_CACHE_S = 300
WEATHER_STALE_FALLBACK_S = 1200
WEATHER_TIMEOUT_S = 5

# The on-air lookup is a scrape of the station's schedule page two hops away,
# so it is cached rather than made once per asking client. A block's own
# ends_at bounds the cache; these are the floor and ceiling around it. The
# floor stops a block that is about to end from being re-fetched on every
# poll; the ceiling keeps a long block (an overnight rotation is hours) from
# going stale if the schedule is changed mid-flight.
ON_AIR_MIN_CACHE_S = 60
ON_AIR_MAX_CACHE_S = 600
ON_AIR_TIMEOUT_S = 10


class MarksRequestError(RuntimeError):
    """An error returned by the machine-authenticated LHS marks bridge."""

    def __init__(self, status: int, message: str) -> None:
        """Initialize a failed marks request."""
        super().__init__(message)
        self.status = status


# Generic ICY radio reaches Music Assistant as a single "StreamTitle" string
# and nothing else -- no album, no artwork, no duration. The station's own
# playlist feed has all three, and the log server already scrapes it, so this
# provider claims stream_metadata for the stations it can enrich and fills it
# from there. The ICY title is still what says *which* song: it is the only
# source that is actually in the audio.
#
# How often the queue controller calls the callback. The work behind it is
# skipped unless the in-band title changed, so this is the resolution at which
# a song change is noticed, not a poll rate.
STREAM_METADATA_INTERVAL_S = 5
PLAYLIST_TIMEOUT_S = 10
PLAYLIST_CACHE_S = 10
AMBIENT_SESSION_MIN_S = 10 * 60
AMBIENT_SESSION_RESUME_GRACE_S = 5 * 60
AMBIENT_SESSION_UPDATE_THRESHOLDS_S = tuple(
    minutes * 60
    for minutes in (
        30,
        45,
        60,
        75,
        90,
        120,
        135,
        150,
        165,
        180,
        210,
        240,
        270,
        300,
        330,
        360,
    )
)
PODCAST_SESSION_MIN_S = 10 * 60
PODCAST_SESSION_UPDATE_THRESHOLDS_S = tuple(minutes * 60 for minutes in (30, 60, 90, 120, 180, 240))

# Keys this provider owns inside StreamDetails.data, namespaced because the
# dict is shared with Music Assistant's own in-band title handoff.
STATION_SLUG_KEY = "listening_habits_station"
STATION_NAME_KEY = "listening_habits_station_name"
STATION_QUEUE_ID_KEY = "listening_habits_queue_id"
LAST_MATCHED_KEY = "listening_habits_matched_title"
LAST_VERBATIM_KEY = "listening_habits_verbatim_title"
LAST_RADIO_PLAY_REF_KEY = "listening_habits_radio_play_ref"
ACTIVE_RADIO_PLAY_KEY = "listening_habits_active_radio_play"

SUPPORTED_FEATURES: set[ProviderFeature] = {ProviderFeature.SCROBBLE}

# Radio, podcast episodes, audiobooks and ambient sounds are listens too.
SUPPORTED_MEDIA_TYPES = frozenset(
    {
        MediaType.TRACK,
        MediaType.RADIO,
        MediaType.PODCAST_EPISODE,
        MediaType.AUDIOBOOK,
        MediaType.SOUND_EFFECT,
    }
)


async def setup(
    mass: MusicAssistant, manifest: ProviderManifest, config: ProviderConfig
) -> ProviderInstanceType:
    """Initialize provider(instance) with given configuration."""
    return ListeningHabitsProvider(mass, manifest, config, SUPPORTED_FEATURES)


class ListeningHabitsProvider(PluginProvider):
    """Plugin provider that logs every play to a Listening Habits server."""

    def __init__(
        self,
        mass: MusicAssistant,
        manifest: ProviderManifest,
        config: ProviderConfig,
        supported_features: set[ProviderFeature],
    ) -> None:
        """Initialize."""
        super().__init__(mass, manifest, config, supported_features)
        self._on_unload: list[Callable[[], None]] = []
        self._vinyl_display = VinylDisplayBridge(self)
        self._quality = QualityCache()
        self._retry_task: asyncio.Task[None] | None = None
        # player_id -> uri of the last play counted for it; see _should_log.
        self._last_counted: dict[str, str] = {}
        # (player_id, uri) -> start time, last elapsed value and the weather
        # observed when the ambient session began.
        self._ambient_sessions: dict[tuple[str, str], dict[str, Any]] = {}
        # (player_id, audiobook_uri) -> most recently observed absolute
        # position and chapter positions already logged during this run.
        self._audiobook_sessions: dict[tuple[str, str], dict[str, Any]] = {}
        # Podcast entries appear while listening and retain one client_ref as
        # their accumulated listening time crosses each update milestone.
        self._podcast_sessions: dict[tuple[str, str], dict[str, Any]] = {}
        self._podcast_state_lock = asyncio.Lock()
        self._podcast_state_path = ""
        # Successful refs, so updating a live ambient row does not inflate the
        # frontend's count of distinct listens this provider has logged.
        self._pushed_client_refs: set[str] = set()
        # What the Now Playing indicator reports. Held in memory only: it
        # describes this run of the provider, and a restart genuinely has
        # nothing to say about pushes it did not make. The backlog on disk is
        # the part that must survive, and it does.
        self._unregister_api: Callable[[], None] | None = None
        self._unregister_on_air: Callable[[], None] | None = None
        self._unregister_stats: Callable[[], None] | None = None
        self._unregister_marks: list[Callable[[], None]] = []
        self._logged_total = 0
        self._session_started_at = int(utc().timestamp())
        self._server_status_cache: tuple[float, dict[str, Any]] | None = None
        self._failed_total = 0
        self._last_result: str | None = None
        self._last_error: str | None = None
        self._last_logged: dict[str, Any] | None = None
        # slug -> (expires_at, payload). Payload may be None: "nothing is
        # scheduled right now" is a real answer and worth not re-asking for.
        self._on_air_cache: dict[str, tuple[float, dict[str, Any] | None]] = {}
        # slug -> (expires_at, plays). Short-lived: only read while an in-band
        # title has no match yet, which is the window where the stream is ahead
        # of the feed and the same question gets asked every few seconds.
        self._playlist_cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}
        # A metadata callback can overlap its previous network lookup. Keep
        # one feed play from entering the ingest queue twice in that window.
        self._radio_log_inflight: set[tuple[str, str]] = set()
        # Successful observations only. A failed refresh must not erase the
        # last known conditions, because they remain a useful fallback for a
        # short window (while retaining their original observed_at value).
        self._weather_cache: tuple[float, dict[str, Any] | None] | None = None
        self._weather_retry_after = 0.0
        self._weather_source: str | None = None
        # Queue-item sessions give a play a stable client_ref before it has
        # crossed the completion threshold. That lets the now-playing memory
        # button queue a mark against the exact play instead of guessing from
        # artist/title.
        self._current_plays: dict[str, dict[str, Any]] = {}
        self._play_refs: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self._pending_marks: dict[str, dict[str, Any]] = {}

    async def get_config_entries(self) -> tuple[ConfigEntry, ...]:
        """Return Config entries to configure this provider."""
        # Only entries that resolve without user input belong here: options are
        # validated against an empty value set when the instance is created, so
        # a required entry with no default makes the provider impossible to
        # load. The endpoint, token and home place are collected by the setup
        # flow into setup_data instead, and read back via get_setup_value.
        entries = [
            entry
            for entry in await ScrobblerConfig.get_shared_config_entries(self.mass, None)
            if entry.key != CONF_SCROBBLE_PLAYERS
        ]
        player_entry = create_scrobble_players_config_entry(self.mass)
        entries.append(
            ConfigEntry(
                key=CONF_EXCLUDED_PLAYERS,
                type=player_entry.type,
                options=player_entry.options,
                multi_value=True,
                default_value=[],
                required=False,
            )
        )
        weather_entities: list[str] = []
        if hass_provider := self.mass.get_provider("hass"):
            hass = cast("HomeAssistantProvider", hass_provider)
            try:
                states = await hass.get_states(domains={"weather"})
                weather_entities = [state["entity_id"] for state in states]
            except Exception as err:  # noqa: BLE001 - isolate optional metadata and ingest failures
                self.logger.debug("Could not discover HA weather entities: %s", err)
        entries.append(
            ConfigEntry(
                key=CONF_WEATHER_ENTITY,
                type=ConfigEntryType.STRING,
                options=[ConfigValueOption(value=entity_id) for entity_id in weather_entities],
                default_value=weather_entities[0] if weather_entities else "",
                required=False,
                advanced=True,
            )
        )
        return tuple(entries)

    async def handle_async_init(self) -> None:
        """Read configuration and prepare the backlog."""
        self._endpoint = str(self.get_setup_value(CONF_ENDPOINT) or "").strip()
        self._token = str(self.get_setup_value(CONF_TOKEN) or "").strip()
        self._home_place = str(self.get_setup_value(CONF_HOME_PLACE) or "").strip() or None
        self._weather_entity = str(self.config.get_value(CONF_WEATHER_ENTITY) or "").strip()
        excluded_players = self.config.get_value(CONF_EXCLUDED_PLAYERS, [])
        self._excluded_player_ids = (
            {str(player_id) for player_id in excluded_players}
            if isinstance(excluded_players, list)
            else set()
        )
        self._scrobbler_config = ScrobblerConfig.create_from_config(self.config)
        self._backlog = DurableQueue(
            os.path.join(self.mass.storage_path, "listening_habits_queue.jsonl"),
            self.logger,
        )
        self._podcast_state_path = os.path.join(
            self.mass.storage_path, "listening_habits_podcast_sessions.json"
        )
        await asyncio.to_thread(self._load_podcast_sessions)

    async def loaded_in_mass(self) -> None:
        """Subscribe to playback events once the provider is live."""
        await super().loaded_in_mass()
        self.logger.info(
            "Song logging enabled after %s seconds of observed playback, including radio songs",
            SONG_LOG_THRESHOLD_S,
        )
        self._on_unload.append(self.mass.subscribe(self._on_queue_updated, EventType.QUEUE_UPDATED))
        self._on_unload.append(
            self.mass.subscribe(self._on_queue_time_updated, EventType.QUEUE_TIME_UPDATED)
        )
        self._retry_task = self.mass.create_task(self._retry_loop())
        # required_scope=None -> any authenticated user. This only reads back
        # what we already logged, and the frontend calls it to render a chip.
        self._unregister_api = self.mass.register_api_command(
            "listening_habits/status", self.get_status
        )
        self._unregister_on_air = self.mass.register_api_command(
            "listening_habits/on_air", self.get_on_air
        )
        self._on_unload.append(
            self.mass.register_api_command(
                "listening_habits/vinyl_now_playing", self._vinyl_display.get_state
            )
        )
        self._unregister_stats = self.mass.register_api_command(
            "listening_habits/stats", self.get_stats
        )
        self._unregister_marks = [
            self.mass.register_api_command("listening_habits/marks", self.get_marks),
            self.mass.register_api_command("listening_habits/set_mark", self.set_mark),
        ]

    async def unload(self, is_removed: bool = False) -> None:
        """Unsubscribe and stop the retry loop."""
        for unsub in self._on_unload:
            unsub()
        self._on_unload.clear()
        if self._unregister_api is not None:
            self._unregister_api()
            self._unregister_api = None
        if self._unregister_on_air is not None:
            self._unregister_on_air()
            self._unregister_on_air = None
        if self._unregister_stats is not None:
            self._unregister_stats()
            self._unregister_stats = None
        for unregister in getattr(self, "_unregister_marks", []):
            unregister()
        self._unregister_marks = []
        if self._retry_task and not self._retry_task.done():
            self._retry_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._retry_task

    async def on_media_item_played(self, report: MediaItemPlaybackProgressReport) -> None:
        """Handle playback progress and log eligible media items."""
        if not hasattr(self, "_backlog") or self.unloading:
            return
        # MA sends periodic progress reports as well as completion reports.
        # Keep filter decisions visible so an excluded play is distinguishable
        # from a progress event that never arrived.
        self.logger.debug(
            "played event: %s - %s (%s, fully_played=%s, is_playing=%s, player=%s)",
            report.artist,
            report.name,
            report.media_type,
            report.fully_played,
            report.is_playing,
            report.player_id,
        )

        if report.media_type not in SUPPORTED_MEDIA_TYPES:
            self.logger.debug("skipped: unsupported media type %s", report.media_type)
            return
        cfg = self._scrobbler_config
        if cfg.mass_userids and report.userid not in cfg.mass_userids:
            self.logger.debug("skipped: user %s not in configured users", report.userid)
            return
        if self._is_player_excluded(report.player_id):
            self.logger.debug("skipped: player %s is excluded", report.player_id)
            return

        if report.media_type is MediaType.SOUND_EFFECT:
            await self._handle_ambient_report(report)
            return

        if report.media_type is MediaType.AUDIOBOOK:
            await self._log_completed_audiobook_chapters(report)

        if report.media_type is MediaType.PODCAST_EPISODE:
            await self._handle_podcast_report(report)
            return

        if report.media_type is MediaType.RADIO:
            queue = self.mass.player_queues.get(str(report.player_id or ""))
            if queue is not None:
                self._observe_song(str(report.player_id or ""), queue)
            return

        if report.media_type is MediaType.TRACK:
            session = self._song_session_for_report(report)
            if session is None:
                return
            session["song_report"] = report
            listen = session.get("song_listen")
            if listen is not None:
                listen.observe(
                    float(report.seconds_played or 0), report.is_playing, time.monotonic()
                )
            await self._log_track_play(report, session)
            queue = self.mass.player_queues.get(str(report.player_id or ""))
            current = getattr(queue, "current_item", None) if queue else None
            if not report.is_playing and (
                current is None
                or str(getattr(current, "queue_item_id", "")) != session.get("queue_item_id")
                or getattr(queue, "state", None) is PlaybackState.IDLE
            ):
                key = (str(report.player_id or ""), str(report.uri))
                refs = self._play_refs.get(key, [])
                if session in refs:
                    refs.remove(session)
                if not refs:
                    self._play_refs.pop(key, None)
            return

        if not self._should_log(report):
            self.logger.debug(
                "skipped: %s (fully_played=%s, is_playing=%s)",
                report.uri,
                report.fully_played,
                report.is_playing,
            )
            return

        client_ref = self._take_play_ref(report)
        payload = (
            self._build_payload(report, client_ref=client_ref)
            if client_ref
            else self._build_payload(report)
        )
        payload.update(await self._weather_snapshot())
        if await self._push(payload):
            # Opportunistic drain: a push that just succeeded is good evidence
            # the server is reachable again.
            await self._backlog.drain(self._push)
        else:
            await self._backlog.append(payload)

    async def get_status(self) -> dict[str, Any]:
        """
        Report ingest health, for the frontend's Now Playing indicator.

        Reports the logging policy and submission health, not the current
        song. Now Playing metadata remains independent of log qualification.

        Never returns the token, only whether one is set.
        """
        weather = await self._weather_snapshot()
        session = await self._server_session_status()
        return {
            "configured": bool(self._endpoint and self._token),
            "song_log_after_s": SONG_LOG_THRESHOLD_S,
            "endpoint": self._endpoint or None,
            "healthy": self._last_result in (None, "ok"),
            "backlog": await self._backlog.depth(),
            "logged_total": session["logged_total"],
            "failed_total": self._failed_total,
            "last_result": self._last_result,
            "last_error": self._last_error,
            "last_logged": session.get("last_logged"),
            "weather": weather or None,
            "weather_entity": self._weather_entity or None,
            "weather_source": self._weather_source,
        }

    async def get_marks(
        self,
        artist: str,
        title: str,
        player_id: str | None = None,
        queue_item_id: str | None = None,
    ) -> dict[str, Any]:
        """Return the LHS marks for the song currently shown by MA."""
        client_ref = self._current_client_ref(player_id, queue_item_id)
        memory_ref = self._current_memory_ref(player_id, queue_item_id)
        result = await self._marks_request(
            "GET",
            params={
                "artist": artist,
                "title": title,
                "client_ref": client_ref,
            },
        )
        if memory_ref:
            # The row may not exist until the provider receives the completed
            # play. It is still a valid current-play target, so let the UI
            # offer memory and let _flush_pending_mark finish it after ingest.
            result["memory_available"] = True
            pending = getattr(self, "_pending_marks", {}).get(memory_ref)
            if pending is not None:
                result["memory"] = bool(pending["wanted"])
                result["memory_pending"] = True
        return result

    async def set_mark(
        self,
        artist: str,
        title: str,
        kind: str,
        wanted: bool,
        player_id: str | None = None,
        queue_item_id: str | None = None,
    ) -> dict[str, Any]:
        """Set one LHS mark, preserving memory's exact-play identity."""
        clean_kind = kind.strip().lower()
        client_ref = self._current_client_ref(player_id, queue_item_id)
        memory_ref = self._current_memory_ref(player_id, queue_item_id)
        if clean_kind == "memory" and not memory_ref:
            raise ValueError("This play is not available to mark as a memory yet")
        if clean_kind == "memory":
            assert memory_ref is not None
        request_ref = memory_ref if clean_kind == "memory" else client_ref
        body = {
            "artist": artist,
            "title": title,
            "kind": clean_kind,
            "wanted": wanted,
            "client_ref": request_ref,
        }
        try:
            result = await self._marks_request("POST", body=body)
        except MarksRequestError as err:
            # The completion event has not reached LHS yet. Keep the user's
            # explicit choice in MA memory and apply it immediately after the
            # normal ingest succeeds.
            if clean_kind == "memory" and memory_ref and getattr(err, "status", None) == 404:
                if wanted:
                    self._pending_marks[memory_ref] = {
                        "artist": artist,
                        "title": title,
                        "kind": "memory",
                        "wanted": True,
                    }
                else:
                    self._pending_marks.pop(memory_ref, None)
                result = await self._marks_request(
                    "GET",
                    params={
                        "artist": artist,
                        "title": title,
                        "client_ref": memory_ref,
                    },
                )
                result["memory"] = bool(wanted)
                result["memory_available"] = True
                result["memory_pending"] = bool(wanted)
            else:
                raise
        return result

    async def get_stats(
        self,
        kind: str,
        artist: str | None = None,
        title: str | None = None,
        album: str | None = None,
        station: str | None = None,
    ) -> dict[str, Any]:
        """Return first/last/count stats for an MA detail-page entity."""
        clean_kind = str(kind or "").strip().lower()
        if clean_kind not in {"track", "album", "artist", "radio"}:
            raise ValueError("stats kind must be track, album, artist, or radio")
        params: dict[str, str] = {"kind": clean_kind}
        if clean_kind == "radio":
            if not station or not str(station).strip():
                raise ValueError("radio stats need a station")
            params["source_name"] = str(station).strip()
        else:
            if not artist or not str(artist).strip():
                raise ValueError(f"{clean_kind} stats need an artist")
            params["artist"] = str(artist).strip()
            if clean_kind == "track":
                if not title or not str(title).strip():
                    raise ValueError("track stats need a title")
                params["title"] = str(title).strip()
            elif clean_kind == "album":
                if not album or not str(album).strip():
                    raise ValueError("album stats need an album")
                params["album"] = str(album).strip()
        return await self._stats_request(params)

    async def get_on_air(self, station: str | None = None) -> dict[str, Any] | None:
        """
        Report who is presenting on a live station right now, or None.

        Exists because MA has nowhere to get this. A station's show and DJ are
        not in the stream: ICY metadata carries the song and nothing else, and
        StreamMetadata.description -- the field built for exactly this -- is
        populated by only a couple of providers, none of which serve this
        station. The log server already scrapes the station's schedule page to
        attribute logged plays, so this asks it rather than growing a second
        scraper here that could disagree with the first.

        `station` is the station name as the player reports it, not a slug;
        resolving it is this provider's job, not the caller's.
        """
        slug = on_air_station_slug(station)
        if not slug or not self._endpoint or not self._token:
            return None
        now = utc().timestamp()
        if (cached := self._on_air_cache.get(slug)) and cached[0] > now:
            return cached[1]
        try:
            async with self.mass.http_session.get(
                on_air_url(self._endpoint, slug),
                headers={"Authorization": f"Bearer {self._token}"},
                timeout=ClientTimeout(total=ON_AIR_TIMEOUT_S),
            ) as response:
                if response.status >= 400:
                    self.logger.debug("on-air lookup for %s returned %s", slug, response.status)
                    return None
                block = self._as_on_air(await response.json())
        except Exception as err:  # noqa: BLE001 - isolate optional metadata and ingest failures
            # Nobody's listening is harmed by not knowing who the DJ is, so a
            # failure here is debug-level and simply uncached: the next poll
            # gets a fresh try rather than inheriting a shrugged-off answer.
            self.logger.debug("on-air lookup for %s failed: %s", slug, err)
            return None
        self._on_air_cache[slug] = (now + self._on_air_ttl(block, now), block)
        return block

    def _is_player_excluded(self, player_id: str | None) -> bool:
        """Return whether the player is opted out of Listening Habits logging."""
        return bool(player_id and player_id in getattr(self, "_excluded_player_ids", set()))

    # ------------------------------------------------------------------
    # events
    # ------------------------------------------------------------------

    def _on_queue_updated(self, event: MassEvent) -> None:
        """
        Snapshot the current item's streamdetails while it is still current.

        See QualityCache: by the time MEDIA_ITEM_PLAYED fires for a track,
        the queue has usually already moved on to the next one.
        """
        if event.object_id is None:
            return
        queue = self.mass.player_queues.get(event.object_id)
        if queue is None or (item := queue.current_item) is None:
            return
        if item.media_item and item.streamdetails:
            self._quality.remember(item.media_item.uri, item.streamdetails)
        player_id = self.mass.player_queues.player_id_for(str(event.object_id))
        self._remember_current_play(player_id, item, elapsed=queue.elapsed_time)
        self._claim_stream_metadata(item)
        self._observe_song(player_id, queue)

    def _on_queue_time_updated(self, event: MassEvent) -> None:
        """Notice a restarted/repeated queue item before it gets logged."""
        queue_id = self.mass.player_queues.player_id_for(str(event.object_id))
        queue = self.mass.player_queues.get(queue_id)
        if queue is None or (item := queue.current_item) is None:
            return
        elapsed = event.data if isinstance(event.data, (int, float)) else None
        session = getattr(self, "_current_plays", {}).get(queue_id)
        if session is None:
            self._remember_current_play(queue_id, item, elapsed=elapsed)
            self._observe_song(queue_id, queue, elapsed=elapsed)
            return
        item_key = str(getattr(item, "queue_item_id", None) or getattr(item.media_item, "uri", ""))
        previous = session.get("last_elapsed")
        if (
            session.get("item_key") == item_key
            and elapsed is not None
            and previous is not None
            and elapsed + 5 < previous
        ):
            # Repeat-one and a manual restart keep the same queue_item_id. A
            # backwards time jump is the only signal that this is now a new
            # play, so give it a fresh ref before the memory button is tapped.
            self._remember_current_play(queue_id, item, elapsed=elapsed, force=True)
            self._observe_song(queue_id, queue, elapsed=elapsed)
            return
        if session.get("item_key") == item_key and elapsed is not None:
            session["last_elapsed"] = float(elapsed)
        else:
            self._remember_current_play(queue_id, item, elapsed=elapsed)
        self._observe_song(queue_id, queue, elapsed=elapsed)

    def _observe_song(
        self, queue_id: str, queue: Any, *, elapsed: float | None = None, wake: bool = True
    ) -> None:
        """Observe the active song and wake its qualified logging path."""
        item = queue.current_item
        session = self._current_plays.get(queue_id)
        if item is None or session is None:
            return
        media_type = getattr(item.media_item, "media_type", None)
        position = float(elapsed if elapsed is not None else getattr(queue, "elapsed_time", 0))
        playing = getattr(queue, "state", None) is PlaybackState.PLAYING
        now = time.monotonic()
        if media_type is MediaType.TRACK:
            listen = session.get("song_listen")
            if listen is None:
                listen = SongListen(position, now, playing, time.time())
                session["song_listen"] = listen
            else:
                listen.observe(position, playing, now)
            if wake and listen.due and (report := session.get("song_report")) is not None:
                self.mass.create_task(self._log_track_play(report, session))
            return
        if media_type is not MediaType.RADIO or item.streamdetails is None:
            return
        details = item.streamdetails
        data = details.data or {}
        meta = details.stream_metadata
        play = data.get(ACTIVE_RADIO_PLAY_KEY)
        if data.get(STATION_SLUG_KEY):
            if not play or data.get(LAST_MATCHED_KEY) != data.get(STREAMDETAILS_INBAND_TITLE_KEY):
                session.pop("radio_listen", None)
                session.pop("radio_identity", None)
                return
            identity = station_play_client_ref(str(data[STATION_SLUG_KEY]), play)
        elif meta and meta.artist and meta.title:
            identity = f"{session['uri']}:{meta.artist.casefold()}:{meta.title.casefold()}"
        else:
            session.pop("radio_listen", None)
            session.pop("radio_identity", None)
            return
        listen = session.get("radio_listen")
        if listen is None or session.get("radio_identity") != identity:
            listen = SongListen(position, now, playing, time.time())
            session["radio_listen"] = listen
            session["radio_identity"] = identity
            session["radio_client_ref"] = (
                identity if play else f"ma-radio:{queue_id}:{time.time_ns()}"
            )
            session["client_ref"] = session["radio_client_ref"]
        else:
            listen.observe(position, playing, now)
        if wake and listen.due and playing:
            self.mass.create_task(self._log_observed_radio(queue_id, details, session))

    async def _log_observed_radio(
        self, queue_id: str, details: StreamDetails, session: dict[str, Any]
    ) -> None:
        """Publish the qualified current radio song without claiming metadata ownership."""
        queue = self.mass.player_queues.get(queue_id)
        if (
            self.unloading
            or queue is None
            or queue.state is not PlaybackState.PLAYING
            or queue.current_item is None
            or queue.current_item.streamdetails is not details
            or queue.current_item.media_item is None
            or self._current_plays.get(queue_id) is not session
        ):
            return
        data = details.data or {}
        if (play := data.get(ACTIVE_RADIO_PLAY_KEY)) and data.get(STATION_SLUG_KEY):
            await self._log_radio_play(details, play, station_slug=str(data[STATION_SLUG_KEY]))
            return
        meta = details.stream_metadata
        if meta is None or not meta.artist or not meta.title:
            return
        identity = f"{session['uri']}:{meta.artist.casefold()}:{meta.title.casefold()}"
        if identity != session.get("radio_identity"):
            return
        cfg = self._scrobbler_config
        queue_data = self.mass.player_queues.queue_data_or_none(queue_id)
        userid = queue_data.userid if queue_data else None
        if (cfg.mass_userids and userid not in cfg.mass_userids) or self._is_player_excluded(
            queue_id
        ):
            return
        listen = session["radio_listen"]
        if not listen.claim():
            return
        self._quality.remember(session["uri"], details)
        report = SimpleNamespace(
            player_id=queue_id,
            uri=session["uri"],
            media_type=MediaType.RADIO,
            name=queue.current_item.media_item.name,
            artist=meta.artist,
            title=meta.title,
            album=meta.album,
            duration=meta.duration,
            image_url=meta.image_url,
            version=None,
            mbid=None,
            artist_mbids=None,
            album_mbid=None,
        )
        payload = self._build_payload(
            cast("MediaItemPlaybackProgressReport", report),
            played_at=datetime.fromtimestamp(listen.started_at, tz=UTC),
            artist=meta.artist,
            title=meta.title,
            client_ref=session["radio_client_ref"],
        )
        payload["show_name"] = None
        payload["dj_name"] = None
        payload.update(await self._weather_snapshot())
        if await self._push(payload):
            await self._backlog.drain(self._push)
        else:
            await self._backlog.append(payload)

    def _remember_current_play(
        self,
        queue_id: str,
        item: QueueItem,
        *,
        elapsed: float | None = None,
        force: bool = False,
    ) -> None:
        """Assign a stable client reference to the queue item currently playing."""
        media = item.media_item
        uri = getattr(media, "uri", None) or getattr(item, "uri", None)
        if not uri:
            return
        queue_id = str(queue_id)
        queue_item_id = getattr(item, "queue_item_id", None)
        item_key = str(queue_item_id or uri)
        current = getattr(self, "_current_plays", {}).get(queue_id)
        if current and current["item_key"] == item_key and not force:
            if elapsed is not None:
                current["last_elapsed"] = float(elapsed)
            return

        stream_meta = getattr(getattr(item, "streamdetails", None), "stream_metadata", None)
        session = {
            "item_key": item_key,
            "queue_item_id": str(queue_item_id) if queue_item_id else None,
            "uri": str(uri),
            "artist": getattr(stream_meta, "artist", None) or getattr(media, "artist", None),
            "title": getattr(stream_meta, "title", None) or getattr(media, "name", None),
            "media_type": getattr(media, "media_type", None),
            "memory_supported": getattr(media, "media_type", None) is not MediaType.AUDIOBOOK,
            "client_ref": f"ma:{queue_id}:{time.time_ns()}",
            "last_elapsed": float(elapsed) if elapsed is not None else None,
        }
        if not hasattr(self, "_current_plays"):
            self._current_plays = {}
        if not hasattr(self, "_play_refs"):
            self._play_refs = {}
        self._current_plays[queue_id] = session
        refs = self._play_refs.setdefault((queue_id, str(uri)), [])
        refs.append(session)
        # A player that is left running for days should not retain every
        # replay of the same URI. The completion handler consumes the oldest
        # reference first, preserving order when a queue repeats a track.
        del refs[:-16]

    def _take_play_ref(self, report: MediaItemPlaybackProgressReport) -> str | None:
        """Take the oldest queued reference for a completed MA play."""
        queue_id = str(report.player_id or "")
        uri = str(report.uri or "")
        refs = getattr(self, "_play_refs", {}).get((queue_id, uri))
        if not refs:
            return None
        session = refs.pop(0)
        if not refs:
            self._play_refs.pop((queue_id, uri), None)
        return str(session["client_ref"])

    # ------------------------------------------------------------------
    # stream metadata
    # ------------------------------------------------------------------

    def _claim_stream_metadata(self, item: QueueItem) -> None:
        """
        Offer to own stream_metadata for a station this provider can enrich.

        Music Assistant lets the provider that serves a stream take over its
        metadata (StreamDetails.stream_metadata_update_callback -- nts,
        radioparadise and bbc_sounds all use it). Generic ICY stations have no
        such provider, so nobody claims them and the browser gets a bare
        "Title-Artist" string.

        This is a plugin, not the provider that owns the item, so it claims the
        slot only when it is empty. That guard is what keeps it from fighting
        an owning provider, or Music Assistant's own HLS metadata handler,
        which sets the same field.

        Called on every queue update rather than once, because there is no
        event for "streamdetails now exist" -- reclaiming an already-claimed
        stream is a no-op by the same guard.
        """
        streamdetails = item.streamdetails
        if streamdetails is None or streamdetails.media_type != MediaType.RADIO:
            return
        if streamdetails.stream_metadata_update_callback is not None:
            return
        if not self._endpoint or not self._token:
            return
        station = item.media_item.name if item.media_item else item.name
        slug = on_air_station_slug(station)
        if not slug:
            return
        data = streamdetails.data if streamdetails.data is not None else {}
        # Tells the ICY reader to hand the in-band title over as data rather
        # than writing stream_metadata itself. Without it both would write.
        data[STREAMDETAILS_INBAND_TITLE_HANDOFF_KEY] = True
        data[STATION_SLUG_KEY] = slug
        data[STATION_NAME_KEY] = station
        queue_id = getattr(item, "queue_id", None) or getattr(streamdetails, "queue_id", None)
        if queue_id:
            data[STATION_QUEUE_ID_KEY] = str(queue_id)
        streamdetails.data = data
        streamdetails.stream_metadata_update_callback = self._update_stream_metadata
        streamdetails.stream_metadata_update_interval = STREAM_METADATA_INTERVAL_S
        self.logger.debug("Owning stream metadata for %s (%s)", station, slug)

    async def _update_stream_metadata(
        self, streamdetails: StreamDetails, elapsed_time: int
    ) -> None:
        """
        Fill stream_metadata from the station's playlist feed.

        The in-band ICY title says which song; the feed says everything else
        about it. Matching the two beats reading the newest feed entry and
        hoping: the feed logs a play when it airs and goes quiet during talk
        breaks, so its newest entry is regularly minutes old and describes a
        song that finished.

        No match is the normal case twice over -- during a talk break there is
        no song, and at the start of one the feed has not logged it yet. Both
        show the ICY title verbatim, which is exactly what Music Assistant
        would have shown anyway, and the second resolves itself on a later
        call once the feed catches up.

        :param streamdetails: StreamDetails to write metadata onto.
        :param elapsed_time: Elapsed playback seconds (unused: a live stream's
            position says nothing about where the current song started).
        """
        data = streamdetails.data if streamdetails.data is not None else {}
        streamdetails.data = data
        icy_title = (data.get(STREAMDETAILS_INBAND_TITLE_KEY) or "").strip()
        slug = data.get(STATION_SLUG_KEY)
        if not icy_title or not slug:
            return
        if data.get(LAST_MATCHED_KEY) == icy_title:
            # Already resolved this song from the feed; nothing changes until
            # the station sends a different title.
            return
        play = match_play(icy_title, await self._station_plays(str(slug)))
        if data.get(STREAMDETAILS_INBAND_TITLE_KEY) != icy_title:
            return
        if play is None:
            # Write it once, then keep asking: a title the feed has not logged
            # yet is indistinguishable from a talk break until it appears.
            if data.get(LAST_VERBATIM_KEY) != icy_title:
                data[LAST_VERBATIM_KEY] = icy_title
                streamdetails.stream_metadata = StreamMetadata(title=icy_title)
            return
        data.pop(LAST_VERBATIM_KEY, None)
        data[LAST_MATCHED_KEY] = icy_title
        data[ACTIVE_RADIO_PLAY_KEY] = dict(play)
        duration = play.get("duration_s")
        streamdetails.stream_metadata = StreamMetadata(
            title=str(play.get("title") or icy_title),
            artist=str(play["artist"]) if play.get("artist") else None,
            album=str(play["album"]) if play.get("album") else None,
            image_url=str(play["artwork_url"]) if play.get("artwork_url") else None,
            duration=int(duration) if duration else None,
        )
        self.logger.debug(
            "Stream metadata for %s: %s - %s", slug, play.get("artist"), play.get("title")
        )
        await self._log_radio_play(streamdetails, play, station_slug=str(slug))

    async def _log_radio_play(  # noqa: PLR0915
        self,
        streamdetails: StreamDetails,
        play: Mapping[str, Any],
        *,
        station_slug: str,
    ) -> None:
        """
        Log the station-feed song currently named by an ICY stream.

        :param streamdetails: The active stream carrying the matched title.
        :param play: The exact station-feed entry matched to that title.
        :param station_slug: Log-server slug for the station.
        """
        data = streamdetails.data or {}
        queue_id = str(
            getattr(streamdetails, "queue_id", None) or data.get(STATION_QUEUE_ID_KEY) or ""
        )
        if not queue_id:
            self.logger.debug("Cannot log radio play without a queue id: %s", play)
            return

        queue_id = self.mass.player_queues.player_id_for(queue_id)
        queue = self.mass.player_queues.get(queue_id)
        queue_item = getattr(queue, "current_item", None) if queue else None
        if (
            queue is None
            or queue.state is not PlaybackState.PLAYING
            or queue_item is None
            or getattr(queue_item, "streamdetails", None) is not streamdetails
        ):
            self.logger.debug("Radio play is no longer the active stream: %s", play)
            return

        media_item = getattr(queue_item, "media_item", None)
        uri = str(getattr(media_item, "uri", None) or "")
        if not uri:
            self.logger.debug("Cannot log radio play without a media URI: %s", play)
            return

        client_ref = station_play_client_ref(station_slug, play)
        if not data.get(STREAMDETAILS_INBAND_TITLE_KEY) or data.get(
            STREAMDETAILS_INBAND_TITLE_KEY
        ) != data.get(LAST_MATCHED_KEY):
            return
        self._observe_song(queue_id, queue, wake=False)
        session = getattr(self, "_current_plays", {}).get(queue_id)
        listen = session.get("radio_listen") if session else None
        if (
            session is None
            or listen is None
            or session.get("radio_identity") != client_ref
            or not listen.due
        ):
            return
        key = (queue_id, client_ref)
        inflight: set[tuple[str, str]] = getattr(self, "_radio_log_inflight", set())
        if data.get(LAST_RADIO_PLAY_REF_KEY) == client_ref or key in inflight:
            return
        inflight.add(key)

        try:
            config = self._scrobbler_config
            queue_data = self.mass.player_queues.queue_data_or_none(queue_id)
            userid = queue_data.userid if queue_data else None
            if config.mass_userids and userid not in config.mass_userids:
                self.logger.debug("skipped radio play for user %s", userid)
                return
            if self._is_player_excluded(queue_id):
                self.logger.debug("skipped radio play for excluded player %s", queue_id)
                return

            raw_played_at = play.get("played_at")
            if raw_played_at is None:
                self.logger.warning("Skipping radio play without a timestamp: %s", play)
                return
            try:
                played_at = datetime.fromtimestamp(float(raw_played_at), tz=UTC)
            except TypeError, ValueError, OSError:
                self.logger.warning("Skipping radio play with invalid timestamp: %s", play)
                return

            artist = str(play.get("artist") or "").strip()
            title = str(play.get("title") or "").strip()
            if not artist or not title:
                self.logger.debug("Skipping incomplete radio play: %s", play)
                return
            if not listen.claim():
                return
            duration_raw = play.get("duration_s")
            try:
                duration_s = int(duration_raw) if duration_raw else None
            except TypeError, ValueError:
                duration_s = None

            # Reuse the normal payload builder so radio rows retain the same
            # provider, player, quality, place and weather fields as tracks.
            self._quality.remember(uri, streamdetails)
            report = SimpleNamespace(
                player_id=queue_id,
                uri=uri,
                media_type=MediaType.RADIO,
                name=str(data.get(STATION_NAME_KEY) or station_slug),
                artist=artist,
                title=title,
                album=play.get("album"),
                duration=duration_s,
                image_url=play.get("artwork_url"),
                version=None,
                mbid=None,
                artist_mbids=None,
                album_mbid=None,
            )
            payload = self._build_payload(
                cast("MediaItemPlaybackProgressReport", report),
                played_at=played_at,
                duration_s=duration_s,
                source_type="radio",
                artist=artist,
                title=title,
                album=play.get("album"),
                client_ref=client_ref,
            )
            # The stream metadata we just filled is the song, not the
            # programme. Do not accidentally publish the song title as a DJ or
            # show name; feed fields win when a station supplies them.
            payload["show_name"] = named_show(play.get("show_name"))
            payload["dj_name"] = play.get("dj_name") or None
            payload["source_confidence"] = "exact"
            payload.update(await self._weather_snapshot())

            # Marks tapped while the song is live should target this exact
            # station airing, not the provisional MA queue reference assigned
            # before the station feed had resolved the title.
            session = getattr(self, "_current_plays", {}).get(queue_id)
            if session and session.get("uri") == uri:
                session["client_ref"] = client_ref

            data[LAST_RADIO_PLAY_REF_KEY] = client_ref
            if await self._push(payload):
                await self._backlog.drain(self._push)
            else:
                await self._backlog.append(payload)
        finally:
            inflight.discard(key)

    async def _station_plays(self, slug: str) -> list[dict[str, Any]]:
        """
        Recent plays for a station, briefly cached, or [] when unavailable.

        A failed lookup returns the stale list rather than nothing: the feed
        being unreachable for one call is no reason to forget a song that is
        still playing.
        """
        now = utc().timestamp()
        cached = self._playlist_cache.get(slug)
        if cached and cached[0] > now:
            return cached[1]
        if not self._endpoint or not self._token:
            return cached[1] if cached else []
        try:
            async with self.mass.http_session.get(
                station_playlist_url(self._endpoint, slug),
                headers={"Authorization": f"Bearer {self._token}"},
                timeout=ClientTimeout(total=PLAYLIST_TIMEOUT_S),
            ) as response:
                if response.status >= 400:
                    self.logger.debug("playlist lookup for %s returned %s", slug, response.status)
                    return cached[1] if cached else []
                payload = await response.json()
        except Exception as err:  # noqa: BLE001 - isolate optional metadata and ingest failures
            # Same posture as the on-air lookup: a missing album name harms
            # nobody's listening, so this is debug-level and simply reuses
            # whatever was last known.
            self.logger.debug("playlist lookup for %s failed: %s", slug, err)
            return cached[1] if cached else []
        plays = payload.get("plays") if isinstance(payload, dict) else None
        plays = plays if isinstance(plays, list) else []
        self._playlist_cache[slug] = (now + PLAYLIST_CACHE_S, plays)
        return plays

    def _should_log(self, report: MediaItemPlaybackProgressReport) -> bool:
        """
        Return whether this report is a completed play we have not already logged.

        MEDIA_ITEM_PLAYED is signalled on *every* progress report, outside the
        `_should_mark_played` guard MA applies to its own playlog -- so a
        consumer that does not deduplicate double-counts. A track is usually
        reported first as the current item when it comes within 10s of the end
        (`is_playing` still true), then again when the queue advances past it.

        The first fully-played report has to count. Some grouped/multi-room
        queues do not emit the later stopped/advanced report, and MA's shared
        scrobbler helper likewise treats `fully_played` alone as completion.
        `_last_counted` suppresses the ordinary second report.

        Keyed on uri because the report carries no queue_item_id, unlike the
        guard upstream.
        """
        key = report.player_id or ""
        if report.fully_played:
            if self._last_counted.get(key) == report.uri:
                return False
            self._last_counted[key] = report.uri
            return True
        # A not-fully-played report for the same item means it started over
        # (repeat one, or a manual seek back), so re-arm to count it again.
        if not report.fully_played and self._last_counted.get(key) == report.uri:
            del self._last_counted[key]
        return False

    def _song_session_for_report(
        self, report: MediaItemPlaybackProgressReport
    ) -> dict[str, Any] | None:
        """Resolve current or ending track reports without consuming an early log's reference."""
        queue_id = str(report.player_id or "")
        current = self._current_plays.get(queue_id)
        if report.is_playing and current and current.get("uri") == report.uri:
            return current
        refs = self._play_refs.get((queue_id, str(report.uri)), [])
        return refs[0] if refs else None

    async def _log_track_play(
        self, report: MediaItemPlaybackProgressReport, session: dict[str, Any]
    ) -> None:
        """Publish one song after a minute, not again at track completion."""
        cfg = self._scrobbler_config
        if (cfg.mass_userids and report.userid not in cfg.mass_userids) or self._is_player_excluded(
            report.player_id
        ):
            return
        listen = session.get("song_listen")
        if self.unloading or listen is None or not listen.claim():
            return
        payload = self._build_payload(
            report,
            client_ref=str(session["client_ref"]),
            played_at=datetime.fromtimestamp(listen.started_at, tz=UTC),
        )
        payload.update(await self._weather_snapshot())
        if await self._push(payload):
            await self._backlog.drain(self._push)
        else:
            await self._backlog.append(payload)

    async def _retry_loop(self) -> None:
        """Drain the backlog periodically, so it empties even with nothing playing."""
        while True:
            await asyncio.sleep(RETRY_INTERVAL_S)
            try:
                await self._backlog.drain(self._push)
            except Exception:
                self.logger.exception("backlog drain failed")

    # ------------------------------------------------------------------
    # payload
    # ------------------------------------------------------------------

    def _build_payload(
        self,
        report: MediaItemPlaybackProgressReport,
        *,
        played_at: datetime | None = None,
        duration_s: int | None = None,
        source_type: str | None = None,
        artist: str | None = None,
        title: str | None = None,
        album: str | None = None,
        client_ref_prefix: str = "ma",
        client_ref: str | None = None,
    ) -> dict[str, Any]:
        """Map a playback report onto the log server's schema."""
        played_at = (played_at or utc()).astimezone()
        streamdetails: StreamDetails | None = self._quality.recall(report.uri)
        audio_format = streamdetails.audio_format if streamdetails else None
        # MA's own notion of lossless, rather than a hardcoded codec list.
        is_lossless = bool(audio_format and audio_format.content_type.is_lossless())
        # Live stream metadata -- the show/DJ data a Home Assistant entity
        # simply does not carry, so these were always null before.
        stream_meta = streamdetails.stream_metadata if streamdetails else None
        station_name = None
        if report.media_type is MediaType.RADIO and streamdetails and streamdetails.data:
            station_name = (
                streamdetails.data.get(STATION_NAME_KEY)
                or streamdetails.data.get("station")
                or streamdetails.data.get("source_name")
            )
        if report.media_type is MediaType.RADIO and not station_name:
            # A provider-owned radio stream may not let this plugin claim its
            # metadata callback. The radio media item itself still carries the
            # stable station name, which is a better source_name than the
            # track album that stream_metadata may contain.
            station_name = str(report.name or "").strip() or None

        device_type, room, device_name = self._describe_player(report.player_id)
        resolved_title = title or report.name
        if title is None and self._scrobbler_config.suffix_version and report.version:
            resolved_title = f"{resolved_title} ({report.version})"

        return {
            "played_at": int(played_at.timestamp()),
            "played_at_local": played_at.isoformat(timespec="seconds"),
            "tz_offset_minutes": int((played_at.utcoffset() or timedelta(0)).total_seconds() // 60),
            "artist": artist or report.artist,
            "title": resolved_title,
            "album": album if album is not None else report.album,
            "duration_s": duration_s if duration_s is not None else report.duration,
            "artwork_url": report.image_url,
            "source_type": source_type
            or (
                "radio"
                if report.media_type is MediaType.RADIO
                else "podcast"
                if report.media_type is MediaType.PODCAST_EPISODE
                else "audiobook"
                if report.media_type is MediaType.AUDIOBOOK
                else "streaming"
            ),
            # The actual streaming service, not the string "Music Assistant" --
            # this is what collapsed every row to one provider before.
            "source_provider": self._describe_source_provider(
                streamdetails.provider if streamdetails else None
            ),
            # Radio's stream metadata uses album for the track's album. The
            # station name is carried in our namespaced streamdetails data so
            # radio detail pages can aggregate by station rather than by the
            # album that happened to be on air.
            "source_name": station_name
            if report.media_type is MediaType.RADIO
            else (stream_meta.album if stream_meta else None),
            "source_app": "Music Assistant",
            "source_uri": report.uri,
            "show_name": stream_meta.title if stream_meta else None,
            "dj_name": stream_meta.artist if stream_meta else None,
            "device_type": device_type,
            "device": device_name,
            "player": device_name,
            "room": room,
            # A fixed player proves its own location; a carried one does not.
            # place_source "player" keeps that provenance honest, and matters
            # practically: the geocode pass only fills rows whose place_source
            # is null/geofence/geocoded, so this is never silently overwritten.
            "place": self._home_place if room else None,
            "place_type": "home" if room else None,
            "place_source": "player" if room else None,
            "audio_format": audio_format.content_type.value.upper() if audio_format else None,
            "bitrate_kbps": audio_format.bit_rate if audio_format else None,
            # bit_depth is only meaningful for lossless; a lossy codec's
            # nominal depth is an artifact of decoding, not of the source.
            "bit_depth": audio_format.bit_depth if audio_format and is_lossless else None,
            "sample_rate_hz": audio_format.sample_rate if audio_format else None,
            "is_lossless": is_lossless,
            "mbid": report.mbid,
            "artist_mbids": report.artist_mbids,
            "album_mbid": report.album_mbid,
            # Namespaced distinctly from the apps' "lh:" and the poller's
            # per-station refs, so a retry from here is never mistaken for a
            # play some other ingest already reported.
            "client_ref": client_ref
            or f"{client_ref_prefix}:{report.player_id}:{int(played_at.timestamp())}",
            "ingest_method": "music_assistant",
        }

    async def _log_completed_audiobook_chapters(
        self, report: MediaItemPlaybackProgressReport
    ) -> None:
        """Log chapter boundaries crossed through ordinary audiobook playback."""
        key = (report.player_id or "", report.uri)
        now = time.monotonic()
        elapsed = max(0, int(report.seconds_played or 0))
        session = self._audiobook_sessions.get(key)
        if session is None:
            self._audiobook_sessions[key] = {
                "elapsed": elapsed,
                "observed_at": now,
                "logged": set(),
            }
            return

        previous = int(session["elapsed"])
        wall_elapsed = max(0.0, now - float(session["observed_at"]))
        session["elapsed"] = elapsed
        session["observed_at"] = now

        if elapsed <= previous:
            return
        # A position leap substantially faster than real playback is a seek,
        # not listening. Start observing at the destination without crediting
        # the chapters jumped over. The generous margin tolerates sparse
        # player updates and accelerated audiobook playback.
        if elapsed - previous > max(120, wall_elapsed * 3 + 30):
            return

        try:
            item = await self.mass.music.get_item_by_uri(report.uri)
        except Exception as err:  # noqa: BLE001 - isolate optional metadata and ingest failures
            self.logger.debug("Could not resolve audiobook chapters for %s: %s", report.uri, err)
            return
        if not (metadata := getattr(item, "metadata", None)):
            return
        chapters = sorted(
            metadata.chapters or [], key=lambda chapter: (chapter.start, chapter.position)
        )
        if not chapters:
            return

        logged: set[int] = session["logged"]
        for index, chapter in enumerate(chapters):
            chapter_end = chapter.end
            if chapter_end is None and index + 1 < len(chapters):
                chapter_end = chapters[index + 1].start
            if chapter_end is None:
                chapter_end = report.duration
            if not chapter_end or chapter_end <= chapter.start:
                continue
            if chapter.position in logged or not (previous < chapter_end <= elapsed):
                continue

            duration = max(1, int(chapter_end - chapter.start))
            payload = self._build_payload(
                report,
                duration_s=duration,
                source_type="audiobook",
                artist=report.artist or "Unknown Author",
                title=chapter.name or f"Chapter {chapter.position}",
                album=report.name,
                client_ref_prefix=f"ma-audiobook-chapter-{chapter.position}",
            )
            payload.update(await self._weather_snapshot())
            logged.add(chapter.position)
            if await self._push(payload):
                await self._backlog.drain(self._push)
            else:
                await self._backlog.append(payload)

    async def _handle_podcast_report(self, report: MediaItemPlaybackProgressReport) -> None:
        """Insert a podcast listen at ten minutes and refresh it at milestones."""
        player_id = report.player_id or ""
        actor_id = report.userid or player_id
        key = (actor_id, report.uri)
        counted_key = f"podcast:{actor_id}"
        if report.fully_played and self._last_counted.get(counted_key) == report.uri:
            return
        now = time.monotonic()
        position = max(0, int(report.seconds_played or 0))
        session = self._podcast_sessions.get(key)

        if session is None:
            # Near the beginning, the first report's position is listening we
            # just observed. A large initial position is a resumed episode and
            # must not claim everything heard in an earlier session.
            initial_listened = position if position <= 120 else 0
            session = {
                "started_at": utc() - timedelta(seconds=initial_listened),
                "position": position,
                "observed_at": now,
                "listened": initial_listened,
                "reported": 0,
                "persisted_listened": initial_listened,
                "client_ref": (
                    self._current_client_ref(player_id, None)
                    or f"ma-podcast-session:{actor_id}:{int(utc().timestamp())}"
                ),
                "weather": await self._weather_snapshot(),
            }
            self._podcast_sessions[key] = session
            await self._save_podcast_sessions()
        else:
            previous_position = int(session["position"])
            wall_elapsed = max(0.0, now - float(session["observed_at"]))
            advance = position - previous_position
            session["position"] = position
            session["observed_at"] = now
            # Negative movement and implausibly fast forward movement are
            # seeks. Observe the destination but do not count the skipped span.
            if 0 < advance <= max(120, wall_elapsed * 3 + 30):
                session["listened"] = int(session["listened"]) + advance

        listened = int(session["listened"])
        reported = int(session["reported"])
        if report.fully_played:
            self._last_counted[counted_key] = report.uri
            listened = max(listened, int(report.duration or 0))
            await self._publish_podcast(report, session, listened, completed=True)
            self._podcast_sessions.pop(key, None)
            await self._save_podcast_sessions()
            return

        if self._last_counted.get(counted_key) == report.uri:
            del self._last_counted[counted_key]

        crossed_update = any(
            reported < threshold <= listened for threshold in PODCAST_SESSION_UPDATE_THRESHOLDS_S
        )
        if (reported == 0 and listened >= PODCAST_SESSION_MIN_S) or crossed_update:
            await self._publish_podcast(report, session, listened)
            await self._save_podcast_sessions()
            return

        # Preserve a useful final duration when playback stops after the row
        # already exists but before the next scheduled milestone.
        if not report.is_playing and reported and listened > reported:
            queue = self.mass.player_queues.get(player_id)
            if queue is None or queue.state is not PlaybackState.PAUSED:
                await self._publish_podcast(report, session, listened)
                await self._save_podcast_sessions()
                return

        if listened - int(session.get("persisted_listened", 0)) >= 30:
            await self._save_podcast_sessions()

    async def _publish_podcast(
        self,
        report: MediaItemPlaybackProgressReport,
        session: dict[str, Any],
        listened: int,
        *,
        completed: bool = False,
    ) -> None:
        """Insert or update the single row for a podcast listening session."""
        payload = self._build_payload(
            report,
            played_at=session["started_at"],
            # duration_s describes the episode; podcast_position_s describes
            # how much of this listening session has actually been heard.
            duration_s=max(listened, int(report.duration or 0)),
            source_type="podcast",
            client_ref_prefix="ma-podcast-session",
        )
        payload["client_ref"] = session["client_ref"]
        checked_at = utc().astimezone()
        payload["podcast_checked_at"] = int(checked_at.timestamp())
        payload["podcast_checked_at_local"] = checked_at.isoformat(timespec="seconds")
        payload["podcast_position_s"] = listened
        payload["podcast_completed"] = completed
        payload.update(session["weather"])
        session["reported"] = listened
        if await self._push(payload):
            await self._backlog.drain(self._push)
        else:
            await self._backlog.append(payload)

    def _load_podcast_sessions(self) -> None:
        """Restore unfinished podcast sessions from the provider storage directory."""
        try:
            with open(self._podcast_state_path, encoding="utf-8") as handle:
                records = json.load(handle)
        except FileNotFoundError, json.JSONDecodeError, OSError:
            return
        if not isinstance(records, list):
            return
        observed_at = time.monotonic()
        for record in records:
            try:
                actor_id = str(record["actor_id"])
                uri = str(record["uri"])
                listened = max(0, int(record["listened"]))
                self._podcast_sessions[(actor_id, uri)] = {
                    "started_at": datetime.fromtimestamp(int(record["started_at"]), tz=UTC),
                    "position": max(0, int(record["position"])),
                    "observed_at": observed_at,
                    "listened": listened,
                    "reported": max(0, int(record.get("reported", 0))),
                    "persisted_listened": listened,
                    "client_ref": str(record["client_ref"]),
                    "weather": record.get("weather") or {},
                }
            except KeyError, TypeError, ValueError:
                continue

    async def _save_podcast_sessions(self) -> None:
        """Atomically persist unfinished podcast sessions for restart-safe resumes."""
        async with self._podcast_state_lock:
            records = []
            for (actor_id, uri), session in self._podcast_sessions.items():
                records.append(
                    {
                        "actor_id": actor_id,
                        "uri": uri,
                        "started_at": int(session["started_at"].timestamp()),
                        "position": int(session["position"]),
                        "listened": int(session["listened"]),
                        "reported": int(session["reported"]),
                        "client_ref": session["client_ref"],
                        "weather": session["weather"],
                    }
                )
            await asyncio.to_thread(self._write_podcast_sessions, records)
            for session in self._podcast_sessions.values():
                session["persisted_listened"] = int(session["listened"])

    def _write_podcast_sessions(self, records: list[dict[str, Any]]) -> None:
        """Write podcast session state through a same-directory atomic replacement."""
        temp_path = f"{self._podcast_state_path}.tmp"
        with open(temp_path, "w", encoding="utf-8") as handle:
            json.dump(records, handle, separators=(",", ":"))
        os.replace(temp_path, self._podcast_state_path)  # noqa: PTH105 - atomic replacement

    async def _handle_ambient_report(self, report: MediaItemPlaybackProgressReport) -> None:
        """Track an ambient sound, including brief Stop -> Play interruptions."""
        player_id = report.player_id or ""
        key = (player_id, report.uri)
        segment_elapsed = max(0, int(report.seconds_played or 0))
        now = utc()
        session = self._ambient_sessions.get(key)

        if session is not None and report.is_playing and "stopped_at" in session:
            stopped_for = (now - session["stopped_at"]).total_seconds()
            if stopped_for <= AMBIENT_SESSION_RESUME_GRACE_S:
                # MA normally resets seconds_played after Stop -> Play. Keep
                # the earlier segment as an offset so the log row's duration
                # remains cumulative while excluding the stopped interval.
                prior_elapsed = int(session["elapsed"])
                session["segment_offset"] = prior_elapsed if segment_elapsed < prior_elapsed else 0
                del session["stopped_at"]
            else:
                session = None

        if session is None:
            session = {
                "started_at": now - timedelta(seconds=segment_elapsed),
                "elapsed": segment_elapsed,
                "segment_offset": 0,
                "reported_elapsed": 0,
                "client_ref": (
                    self._current_client_ref(player_id, None)
                    or f"ma-ambient:{player_id}:{int(now.timestamp())}"
                ),
                "weather": await self._weather_snapshot(),
            }
            self._ambient_sessions[key] = session

        elapsed = int(session.get("segment_offset", 0)) + segment_elapsed
        session["elapsed"] = max(int(session["elapsed"]), elapsed)

        if report.is_playing:
            # A fresh progress event re-arms the same URI for a later session.
            if self._last_counted.get(player_id) == report.uri:
                del self._last_counted[player_id]
            reported_elapsed = int(session["reported_elapsed"])
            crossed_update = any(
                reported_elapsed < threshold <= elapsed
                for threshold in AMBIENT_SESSION_UPDATE_THRESHOLDS_S
            )
            if (reported_elapsed == 0 and elapsed >= AMBIENT_SESSION_MIN_S) or crossed_update:
                await self._publish_ambient(report, session, elapsed)
            return

        queue = self.mass.player_queues.get(player_id)
        if queue is not None and queue.state is PlaybackState.PAUSED:
            return

        elapsed = max(elapsed, int(session["elapsed"]))
        session.setdefault("stopped_at", now)
        if elapsed < AMBIENT_SESSION_MIN_S:
            self.logger.debug(
                "skipped ambient session shorter than %ss: %s (%ss)",
                AMBIENT_SESSION_MIN_S,
                report.name,
                elapsed,
            )
            return
        if self._last_counted.get(player_id) == report.uri:
            return
        self._last_counted[player_id] = report.uri

        await self._publish_ambient(report, session, elapsed)

    async def _publish_ambient(
        self,
        report: MediaItemPlaybackProgressReport,
        session: dict[str, Any],
        elapsed: int,
    ) -> None:
        """Insert or refresh the single row representing an ambient session."""
        payload = self._build_payload(
            report,
            played_at=session["started_at"],
            duration_s=elapsed,
            source_type="ambient",
            artist="Ambient Sounds",
            client_ref_prefix="ma-ambient",
            client_ref=session.get("client_ref"),
        )
        if not payload.get("artwork_url"):
            # Sound-effect providers commonly have a provider icon but no
            # album-style media image. Register that bundled source artwork
            # with MA's existing image proxy, which Listening Habits already
            # knows how to relay to browsers securely.
            source_provider = report.uri.partition("://")[0]
            icon_data = self.mass.get_provider_icon_data(source_provider, ProviderIconVariant.DARK)
            if icon_data:
                payload["artwork_url"] = self.mass.metadata.get_image_url(
                    MediaItemImage(
                        type=ImageType.THUMB,
                        path=icon_data,
                        provider=source_provider,
                        remotely_accessible=False,
                    )
                )
        payload.update(session["weather"])
        # Mark the interval when queued too; otherwise every progress report
        # would append another copy while the endpoint is unavailable.
        session["reported_elapsed"] = elapsed
        if await self._push(payload):
            await self._backlog.drain(self._push)
        else:
            await self._backlog.append(payload)

    async def _weather_snapshot(self) -> dict[str, Any]:
        """Return a cached best-effort observation from HA, then Open-Meteo."""
        now = time.monotonic()
        if self._weather_cache and now - self._weather_cache[0] < WEATHER_FRESH_CACHE_S:
            return dict(self._weather_cache[1] or {})
        if now < self._weather_retry_after:
            if self._weather_cache and now - self._weather_cache[0] < WEATHER_STALE_FALLBACK_S:
                return dict(self._weather_cache[1] or {})
            return {}
        snapshot: dict[str, Any] | None = None
        hass = cast("HomeAssistantProvider | None", self.mass.get_provider("hass"))
        try:
            if hass:
                states = await hass.get_states(
                    entity_ids=[self._weather_entity] if self._weather_entity else None,
                    domains=None if self._weather_entity else {"weather"},
                )
                if states:
                    snapshot = snapshot_from_hass_state(states[0])
                    if snapshot is not None:
                        self._weather_source = states[0]["entity_id"]
            if snapshot is None and hass:
                config = await hass.hass.send_command("get_config")
                latitude = config.get("latitude")
                longitude = config.get("longitude")
                if latitude is not None and longitude is not None:
                    async with asyncio.timeout(WEATHER_TIMEOUT_S):
                        async with self.mass.http_session.get(
                            "https://api.open-meteo.com/v1/forecast",
                            params={
                                "latitude": latitude,
                                "longitude": longitude,
                                "current": (
                                    "temperature_2m,apparent_temperature,weather_code,"
                                    "cloud_cover,wind_speed_10m"
                                ),
                                "temperature_unit": "celsius",
                                "wind_speed_unit": "kmh",
                                "timezone": "auto",
                            },
                        ) as response:
                            response.raise_for_status()
                            snapshot = snapshot_from_open_meteo(await response.json())
                            if snapshot is not None:
                                self._weather_source = "Open-Meteo"
        except Exception as err:  # noqa: BLE001 - isolate optional metadata and ingest failures
            self.logger.debug("Weather snapshot unavailable: %s", err)
        if snapshot is not None:
            self._weather_cache = (now, snapshot)
            self._weather_retry_after = 0.0
            return dict(snapshot)
        # Avoid putting two failing network calls in front of every song while
        # either weather source is down. Try again when the normal fresh-cache
        # interval has elapsed.
        self._weather_retry_after = now + WEATHER_FRESH_CACHE_S
        if self._weather_cache and now - self._weather_cache[0] < WEATHER_STALE_FALLBACK_S:
            self.logger.debug("Using the last weather observation after refresh failure")
            return dict(self._weather_cache[1] or {})
        return {}

    def _describe_source_provider(self, instance_id: str | None) -> str | None:
        """Return a readable name for the streaming service, e.g. "Tidal"."""
        if not instance_id:
            return None
        # `StreamDetails.provider` is an *instance* id -- the domain plus a
        # suffix MA generated when that account was added, as in
        # "tidal--PoeusMTs". Unique and stable while the account lives, but it
        # reads like noise in a listening log, and the suffix is regenerated if
        # the account is ever removed and re-added, which would quietly split
        # one service into two in any group-by over the history.
        provider = self.mass.get_provider(instance_id, return_unavailable=True)
        if provider is None:
            # An account that has since been deleted no longer resolves. Keep
            # the raw id: unreadable beats losing the only record of where the
            # audio came from.
            return instance_id
        # Honours a name set in MA's provider settings, and disambiguates a
        # second account of the same service as "Tidal [2]".
        return provider.name

    def _describe_player(self, player_id: str | None) -> tuple[str | None, str | None, str | None]:
        """Return (device_type, room, display_name) for the player that played this."""
        if not player_id:
            return None, None, None
        player = self.mass.players.get_player(self.mass.player_queues.player_id_for(player_id))
        if player is None:
            return None, None, None
        name = player.name
        device_type, room = guess_device_type_and_room(name)
        if device_type is not None:
            return device_type, room, name
        # The name carried no model word -- most players here are named for
        # where they are ("Kitchen", "Hallway"), so the whole name is the room
        # and the hardware has to come from the provider that created the
        # player rather than from the text.
        info = player.device_info
        device_type, fixed = device_type_from_model(
            info.manufacturer if info else None,
            info.model if info else None,
        )
        # A device that gets carried around has no meaningful room, even
        # though the name would otherwise read like one.
        return device_type, (name or None) if fixed else None, name

    # ------------------------------------------------------------------
    # transport
    # ------------------------------------------------------------------

    def _current_client_ref(self, player_id: str | None, queue_item_id: str | None) -> str | None:
        """Return the client reference for the active queue item, if known."""
        if not player_id:
            return None
        player_key = self.mass.player_queues.player_id_for(str(player_id))
        queue = self.mass.player_queues.get(player_key)
        if queue is not None and (item := queue.current_item) is not None:
            self._remember_current_play(player_key, item)
        session = getattr(self, "_current_plays", {}).get(player_key)
        if session is None:
            return None
        if queue_item_id and session.get("queue_item_id") != str(queue_item_id):
            return None
        return str(session["client_ref"])

    def _current_memory_ref(self, player_id: str | None, queue_item_id: str | None) -> str | None:
        """Return a current ref only when this media type has a single listen row."""
        client_ref = self._current_client_ref(player_id, queue_item_id)
        if not client_ref or not player_id:
            return None
        session = getattr(self, "_current_plays", {}).get(
            self.mass.player_queues.player_id_for(str(player_id))
        )
        if session is None or not session.get("memory_supported", True):
            return None
        return client_ref

    def _marks_url(self) -> str:
        """Build the machine-authenticated marks URL from the ingest URL."""
        return f"{api_root(self._endpoint)}/api/marks"

    async def _marks_request(
        self,
        method: str,
        *,
        params: dict[str, str | None] | None = None,
        body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Call the LHS marks bridge using the provider's private token."""
        request = (
            self.mass.http_session.get(
                self._marks_url(),
                params={key: value for key, value in (params or {}).items() if value is not None},
                headers={"Authorization": f"Bearer {self._token}"},
                timeout=ClientTimeout(total=PUSH_TIMEOUT_S),
            )
            if method == "GET"
            else self.mass.http_session.post(
                self._marks_url(),
                json=body or {},
                headers={"Authorization": f"Bearer {self._token}"},
                timeout=ClientTimeout(total=PUSH_TIMEOUT_S),
            )
        )
        async with request as response:
            try:
                payload = await response.json()
            except Exception:  # noqa: BLE001 - invalid response body
                payload = {}
            if response.status >= 400:
                message = payload.get("error") if isinstance(payload, dict) else None
                raise MarksRequestError(
                    response.status, message or f"marks request failed ({response.status})"
                )
            if not isinstance(payload, dict):
                raise TypeError("marks endpoint returned an invalid response")
            return payload

    async def _flush_pending_mark(self, client_ref: str) -> None:
        """Apply a memory tapped before its completed listen reached LHS."""
        pending = getattr(self, "_pending_marks", {}).get(client_ref)
        if pending is None:
            return
        try:
            await self._marks_request(
                "POST",
                body={**pending, "client_ref": client_ref},
            )
        except Exception as err:  # noqa: BLE001 - isolate optional metadata and ingest failures
            self.logger.debug("Could not apply pending Listening Habits mark: %s", err)
            return
        self._pending_marks.pop(client_ref, None)

    async def _push(self, payload: dict[str, Any]) -> bool:
        """POST one payload. Returns True only if the server accepted it."""
        # A radio queue can briefly emit the station item itself before its
        # stream metadata resolves to a song.  That snapshot has a useful
        # source/station name but no artist, so it is not a listen and cannot
        # satisfy the log server's required artist/title contract.  Drop it
        # before HTTP rather than turning a harmless metadata gap into a red
        # 422 status and a misleading failed-listen counter.
        if (
            not str(payload.get("artist") or "").strip()
            or not str(payload.get("title") or "").strip()
        ):
            self.logger.debug(
                "skipped incomplete Listening Habits payload: %s - %s",
                payload.get("artist"),
                payload.get("title"),
            )
            return True
        try:
            async with self.mass.http_session.post(
                self._endpoint,
                json=payload,
                headers={"Authorization": f"Bearer {self._token}"},
                timeout=ClientTimeout(total=PUSH_TIMEOUT_S),
            ) as response:
                if response.status < 300:
                    self.logger.debug("logged %s - %s", payload.get("artist"), payload.get("title"))
                    client_ref = payload.get("client_ref")
                    is_new_listen = not client_ref or client_ref not in self._pushed_client_refs
                    if client_ref:
                        self._pushed_client_refs.add(client_ref)
                    self._note_result("ok", count_success=is_new_listen)
                    self._last_logged = {
                        "artist": payload.get("artist"),
                        "title": payload.get("title"),
                        "at": utc().timestamp(),
                    }
                    if client_ref:
                        await self._flush_pending_mark(str(client_ref))
                    return True
                # An auth failure is a *configuration* error, not a bad
                # payload: the play is perfectly good and will be accepted as
                # soon as the token is corrected. Dropping it here is how a
                # single mistyped token silently destroys every listen it
                # touches, so these go to the backlog instead.
                if response.status in (401, 403):
                    self.logger.error(
                        "server refused our token (%s), queued -- check the provider token "
                        "matches LHS_TOKEN on the log server",
                        response.status,
                    )
                    self._note_result("refused", f"token rejected ({response.status})")
                    return False
                # Any other 4xx is the server refusing this payload, not a
                # transport problem -- retrying it forever would wedge the
                # backlog behind a row that will never be accepted.
                if 400 <= response.status < 500 and response.status not in (408, 429):
                    self.logger.error(
                        "server rejected play (%s: %s), dropping: %s",
                        response.status,
                        (await response.text())[:200],
                        payload.get("client_ref"),
                    )
                    self._note_result("rejected", f"server rejected the play ({response.status})")
                    return True
                self.logger.warning("push failed with status %s, queued", response.status)
                self._note_result("error", f"HTTP {response.status}")
        except Exception as err:  # noqa: BLE001 - isolate optional metadata and ingest failures
            self.logger.warning("push failed (%s), queued", err)
            self._note_result("error", str(err))
        return False

    def _note_result(
        self,
        result: str,
        error: str | None = None,
        *,
        count_success: bool = True,
    ) -> None:
        """
        Remember how the last push went, for the Now Playing indicator.

        "rejected" counts as a failure here even though _push returns True for
        it. True there means "stop retrying this payload", which is a backlog
        decision; from the listener's point of view the play was still lost,
        and an indicator that called that success would be lying.
        """
        self._last_result = result
        self._last_error = error
        if result == "ok" and count_success:
            self._logged_total += 1
        elif result != "ok":
            self._failed_total += 1

    async def _server_session_status(self) -> dict[str, Any]:
        """Read all MA-backed listens recorded since this provider loaded."""
        now = time.monotonic()
        if self._server_status_cache and now - self._server_status_cache[0] < 10:
            return dict(self._server_status_cache[1])
        if not self._endpoint or not self._token:
            return {"logged_total": self._logged_total, "last_logged": self._last_logged}
        try:
            async with self.mass.http_session.get(
                f"{self._endpoint.rstrip('/')}/status",
                params={"since": self._session_started_at},
                headers={"Authorization": f"Bearer {self._token}"},
                timeout=ClientTimeout(total=PUSH_TIMEOUT_S),
            ) as response:
                response.raise_for_status()
                payload = await response.json()
                payload["logged_total"] = max(
                    self._logged_total, int(payload.get("logged_total", 0))
                )
                local_at = float((self._last_logged or {}).get("at", 0))
                server_at = float((payload.get("last_logged") or {}).get("at", 0))
                if local_at > server_at:
                    payload["last_logged"] = self._last_logged
                self._server_status_cache = (now, payload)
                return dict(payload)
        except Exception as err:  # noqa: BLE001 - isolate optional metadata and ingest failures
            self.logger.debug("Could not read Listening Habits session count: %s", err)
            return {"logged_total": self._logged_total, "last_logged": self._last_logged}

    async def _stats_request(self, params: dict[str, str]) -> dict[str, Any]:
        """Read one entity's aggregate from the private Listening Habits API."""
        if not self._endpoint or not self._token:
            return {"found": False}
        try:
            async with self.mass.http_session.get(
                f"{api_root(self._endpoint)}/api/detail",
                params=params,
                headers={"Authorization": f"Bearer {self._token}"},
                timeout=ClientTimeout(total=PUSH_TIMEOUT_S),
            ) as response:
                try:
                    payload = await response.json()
                except Exception:  # noqa: BLE001 - invalid response body
                    payload = {}
                if response.status >= 400:
                    message = payload.get("error") if isinstance(payload, dict) else None
                    raise RuntimeError(  # noqa: TRY301
                        message or f"stats request failed ({response.status})"
                    )
                if not isinstance(payload, dict):
                    raise TypeError("stats endpoint returned an invalid response")  # noqa: TRY301
                return payload
        except Exception as err:  # noqa: BLE001 - isolate optional metadata and ingest failures
            # Detail pages are decoration. A temporary log-server failure must
            # never interfere with playback or make the MA page unusable.
            self.logger.debug("Could not read Listening Habits stats: %s", err)
            return {"found": False}

    @staticmethod
    def _on_air_ttl(block: dict[str, Any] | None, now: float) -> float:
        """
        How long an on-air answer stays good for, from the block's own end time.

        A block knows when it is over, which beats any fixed interval: an hour
        into a three-hour show there is provably nothing to re-ask, and thirty
        seconds before the handover there provably is.
        """
        ends_at = (block or {}).get("ends_at")
        if not ends_at:
            return ON_AIR_MIN_CACHE_S
        try:
            remaining = datetime.fromisoformat(str(ends_at)).timestamp() - now
        except ValueError:
            return ON_AIR_MIN_CACHE_S
        return min(max(remaining, ON_AIR_MIN_CACHE_S), ON_AIR_MAX_CACHE_S)

    @staticmethod
    def _as_on_air(block: Any) -> dict[str, Any] | None:
        """
        Reshape a log-server on-air block for display, or None if it says nothing.

        A block with neither a host nor a nameable show is indistinguishable
        from no answer at all, so it is reported as none rather than as an
        object of nulls the caller then has to test field by field.
        """
        if not isinstance(block, dict):
            return None
        show = named_show(block.get("show_name"))
        host = str(block.get("host_name") or "").strip() or None
        if not show and not host:
            return None
        return {
            "station": block.get("station"),
            "show_name": show,
            "host_name": host,
            "hosts": block.get("hosts") or [],
            "starts_at": block.get("starts_at"),
            "ends_at": block.get("ends_at"),
        }
