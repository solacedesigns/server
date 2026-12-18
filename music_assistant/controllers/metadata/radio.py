"""
Radio stream artwork lookup for the Metadata Controller.

Provides the RadioArtworkMixin, mixed into the MetaDataController, which resolves
artist/track artwork for radio streams by matching the station's now-playing
metadata against the local library and MusicBrainz/online metadata providers.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from io import BytesIO
from time import time
from typing import TYPE_CHECKING, Any

import aiohttp
from music_assistant_models.enums import ExternalID, ImageType, ProviderFeature
from music_assistant_models.errors import (
    InvalidDataError,
    MediaNotFoundError,
    MusicAssistantError,
    ProviderUnavailableError,
    ResourceTemporarilyUnavailable,
    RetriesExhausted,
)
from music_assistant_models.helpers import create_safe_string
from music_assistant_models.media_items import (
    Album,
    Artist,
    ItemMapping,
    MediaItemImage,
    MediaItemMetadata,
    Track,
)
from music_assistant_models.unique_list import UniqueList
from PIL import Image, UnidentifiedImageError

from music_assistant.helpers.compare import compare_strings
from music_assistant.helpers.images import get_image_data, is_svg_data
from music_assistant.helpers.tags import split_artists
from music_assistant.helpers.throttle_retry import parse_retry_after
from music_assistant.helpers.util import parse_title_and_version
from music_assistant.providers.itunes_artwork import ITunesArtworkMetadataProvider

from .constants import (
    AD_DETECTION_PHRASES,
    CACHE_CATEGORY_RADIO_ARTWORK,
    CACHE_EXPIRATION_RADIO_ARTWORK,
    CACHE_EXPIRATION_RADIO_ARTWORK_MISS,
    CONF_ENABLE_RADIO_METADATA_LOOKUP,
)

RADIO_ARTWORK_TARGET_SIZE = 512
RADIO_ARTWORK_IMAGE_PROVIDER = "radio_artwork"

if TYPE_CHECKING:
    import logging

    from music_assistant_models.streamdetails import StreamDetails

    from music_assistant import MusicAssistant
    from music_assistant.models.metadata_provider import MetadataProvider
    from music_assistant.providers.musicbrainz import MusicbrainzProvider
    from music_assistant.providers.musicbrainz.models import MusicBrainzReleaseGroup


class RadioArtworkMixin:
    """
    Radio stream artwork functionality for the MetaDataController.

    Expects to be mixed with a class providing ``mass``, ``logger``, ``domain``,
    the ``providers`` property and the ``get_image_url`` method.
    """

    if TYPE_CHECKING:
        mass: MusicAssistant
        logger: logging.Logger
        domain: str

        @property
        def providers(self) -> list[MetadataProvider]: ...  # noqa: D102

        def get_image_url(  # noqa: D102
            self,
            image: MediaItemImage,
            size: int = 0,
            prefer_proxy: bool = False,
            image_format: str | None = None,
            prefer_stream_server: bool = False,
        ) -> str: ...

    async def get_track_metadata_by_name(
        self,
        artist_name: str,
        track_name: str,
        album_name: str | None = None,
    ) -> tuple[MediaItemMetadata | None, str | None, str | None, str | None]:
        """
        Search for track/artist metadata by name.

        Checks library first for immediate results, then falls back to
        MusicBrainz for external metadata lookups.

        :param artist_name: Artist name to search for.
        :param track_name: Track title to search for.
        :param album_name: Album announced by the stream, used to refine which artwork is chosen.
        :returns: Tuple of (metadata, source_description, corrected_artist, corrected_track).
        """
        # Clean track name by stripping version suffixes and featuring credits
        clean_track_name, _ = parse_title_and_version(track_name, strip_for_search=True)

        # Check library track first - fast, no API calls, respects user-curated images
        if metadata := await self._get_library_track_metadata(artist_name, clean_track_name):
            return metadata, "library track", artist_name, clean_track_name

        # Use MusicBrainz to get IDs for accurate external metadata lookups
        musicbrainz = self.mass.metadata.musicbrainz
        if not musicbrainz:
            # No MusicBrainz, try library artist as fallback
            if metadata := await self._get_library_artist_metadata(artist_name):
                return metadata, f"library artist '{artist_name}'", artist_name, clean_track_name
            return None, None, None, None

        mb_result, swapped = await self._search_musicbrainz_with_variants(
            musicbrainz, artist_name, clean_track_name
        )

        if not mb_result:
            self.logger.debug("No MusicBrainz match for '%s - %s'", artist_name, clean_track_name)
            # No MB match, try library artist as fallback
            if metadata := await self._get_library_artist_metadata(artist_name):
                return metadata, f"library artist '{artist_name}'", artist_name, clean_track_name
            return None, None, None, None

        mb_artist, mb_release_groups = mb_result
        if swapped:
            # Swap the variables so subsequent lookups use the correct order
            artist_name, clean_track_name = clean_track_name, artist_name
            self.logger.debug(
                "MusicBrainz matched with swapped artist/track: '%s - %s'",
                artist_name,
                clean_track_name,
            )

        # Prefer single artwork (exact track art), then fall back to album artwork
        singles = [rg for rg in mb_release_groups if rg.primary_type == "Single"]
        albums = [rg for rg in mb_release_groups if rg.primary_type == "Album"]

        # When the station told us the album, move a matching release group to the front so
        # the cover reflects the broadcast release rather than an arbitrary one. This only
        # reorders within each type; singles still take precedence over albums.
        if album_name:
            singles = self._prioritize_release_groups(singles, album_name)
            albums = self._prioritize_release_groups(albums, album_name)

        for mb_release_group in singles:
            if result := await self._get_release_group_artwork(mb_release_group):
                thumb, provider_name = result
                return (
                    thumb,
                    f"single '{mb_release_group.title}' via {provider_name}",
                    artist_name,
                    clean_track_name,
                )

        if singles:
            self.logger.debug(
                "No artwork found for single release of '%s - %s', trying album artwork",
                artist_name,
                clean_track_name,
            )

        for mb_release_group in albums:
            if result := await self._get_release_group_artwork(mb_release_group):
                thumb, provider_name = result
                return (
                    thumb,
                    f"album '{mb_release_group.title}' via {provider_name}",
                    artist_name,
                    clean_track_name,
                )

        # Log when falling back to artist artwork
        self.logger.debug(
            "No album artwork for '%s - %s', trying artist artwork",
            artist_name,
            clean_track_name,
        )

        # Check library for artist before external lookup
        if metadata := await self._get_library_artist_metadata(mb_artist.name):
            return metadata, f"library artist '{mb_artist.name}'", artist_name, clean_track_name

        # Fall back to external artist artwork
        temp_artist = Artist(
            item_id="temp",
            provider="temp",
            name=mb_artist.name,
            provider_mappings=set(),
        )
        temp_artist.mbid = mb_artist.id
        for provider in self.providers:
            if ProviderFeature.ARTIST_METADATA not in provider.supported_features:
                continue
            try:
                if artist_metadata := await provider.get_artist_metadata(temp_artist):
                    if artist_thumb := self._get_thumb_image(artist_metadata):
                        return (
                            artist_thumb,
                            f"artist '{mb_artist.name}' via {provider.name}",
                            artist_name,
                            clean_track_name,
                        )
            except (
                ProviderUnavailableError,
                ResourceTemporarilyUnavailable,
                RetriesExhausted,
                InvalidDataError,
            ):
                pass

        return None, None, None, None

    def get_radio_stream_station_image(self, streamdetails: StreamDetails) -> str | None:
        """
        Get the station image URL of the queue item that owns the given streamdetails.

        :param streamdetails: StreamDetails for the radio stream.
        """
        if streamdetails.queue_id and (
            queue := self.mass.player_queues.get(streamdetails.queue_id)
        ):
            current_item = queue.current_item
            # the first in-band metadata of a freshly started station can arrive while the
            # queue still reports the previous item as current, so only take the image
            # from an item that actually holds these streamdetails
            if (
                current_item
                and current_item.streamdetails is streamdetails
                and current_item.media_item
                and (station_image := current_item.media_item.image)
            ):
                return self.get_image_url(station_image)
        return None

    @staticmethod
    def normalize_radio_artist_name(artist_name: str) -> str:
        """
        Normalize artist name from radio stream metadata.

        Handles common formats like "Squier, Billy" -> "Billy Squier" while
        avoiding mangling of names like "Lipps, Inc." or "Portugal. The Man".

        :param artist_name: Raw artist name to normalize.
        """
        # Business/title suffixes that should not be flipped
        no_flip_suffixes = ("inc", "inc.", "ltd", "ltd.", "llc", "corp")
        # Specific known bands that are 2 words total and split by a comma
        valid_artist_names = {
            "hello, goodbye",
            "wait, what",
            "goodnight, sunrise",
            "slaughter beach, dog",
            "mount, eerie",
            "american, native",
        }

        normalized = artist_name.replace("_", " ")

        if "," not in normalized:
            return normalized

        # Check against known artist exceptions first
        if normalized.lower() in valid_artist_names:
            return normalized

        # Don't flip if contains "and" or "&" (e.g., "Crosby, Stills & Nash")
        if " and " in normalized.lower() or " & " in normalized:
            return normalized

        parts = normalized.split(",", 1)
        if len(parts) != 2:
            return normalized

        before_comma = parts[0].strip()
        after_comma = parts[1].strip()
        after_comma_lower = after_comma.lower()

        # Don't flip if suffix is a business/title term
        if after_comma_lower in no_flip_suffixes:
            return normalized

        # Flip if suffix is exactly "The" (e.g., "Beatles, The" -> "The Beatles")
        if after_comma_lower == "the":
            return f"{after_comma} {before_comma}"

        # Don't flip if 2+ words after comma (e.g., "Portugal, The Man")
        if len(after_comma.split()) >= 2:
            return normalized

        # Standard flip (e.g., "Squier, Billy" -> "Billy Squier")
        return f"{after_comma} {before_comma}"

    async def get_image_url_by_name(
        self,
        artist_name: str,
        track_name: str,
        fallback_image_url: str | None = None,
        album_name: str | None = None,
    ) -> tuple[str | None, str | None, str | None]:
        """
        Look up artwork by artist and track name.

        Searches library and external providers for matching artwork.
        Also returns corrected artist/track names if the search detects
        swapped metadata (e.g., "Track - Artist" instead of "Artist - Track").

        :param artist_name: Artist name to search for.
        :param track_name: Track title to search for.
        :param fallback_image_url: Fallback image URL if no artwork found.
        :param album_name: Album announced by the stream, used to refine which artwork is chosen.
        :returns: Tuple of (image_url, corrected_artist, corrected_track).
        """
        if " / " in artist_name:
            artist_name = artist_name.split(" / ", 1)[0].strip()
        else:
            artists_tuple = split_artists(artist_name)
            artist_name = artists_tuple[0] if artists_tuple else artist_name

        if any(phrase in artist_name.lower() for phrase in AD_DETECTION_PHRASES):
            return fallback_image_url, None, None

        # album_name influences which release group's artwork is chosen, so it must be
        # part of the cache key, else two albums for the same track would alias.
        album_key = create_safe_string(album_name) if album_name else ""
        cache_key = f"itunes-first|{artist_name.lower()}|{track_name.lower()}|{album_key}"
        cached_result = await self.mass.cache.get(
            key=cache_key,
            category=CACHE_CATEGORY_RADIO_ARTWORK,
        )
        if cached_result is not None:
            if cached_result != "":
                self.logger.debug(
                    "Radio artwork for '%s - %s': cached",
                    artist_name,
                    track_name,
                )
                return str(cached_result), None, None
            self.logger.debug(
                "Radio artwork for '%s - %s': cached miss",
                artist_name,
                track_name,
            )
            return fallback_image_url, None, None

        # A station-provided image always wins. When it has no image, prefer
        # Apple's exact song artwork before MusicBrainz release-group providers;
        # broad metadata sources can otherwise select an album or compilation
        # cover for a radio play.
        image_url = None
        if not fallback_image_url:
            image_url = await self._get_itunes_artwork_by_name(artist_name, track_name, album_name)
            if image_url:
                await self.mass.cache.set(
                    key=cache_key,
                    data=image_url,
                    expiration=CACHE_EXPIRATION_RADIO_ARTWORK,
                    category=CACHE_CATEGORY_RADIO_ARTWORK,
                )
                self.logger.debug(
                    "Radio artwork found for '%s - %s': iTunes song lookup",
                    artist_name,
                    track_name,
                )
                return image_url, None, None

        corrected_artist = None
        corrected_track = None
        try:
            (
                metadata,
                source,
                corrected_artist,
                corrected_track,
            ) = await self.get_track_metadata_by_name(
                artist_name=artist_name,
                track_name=track_name,
                album_name=album_name,
            )
            # Use corrected artist/track for logging if available (handles swapped metadata)
            log_artist = corrected_artist or artist_name
            log_track = corrected_track or track_name
            if metadata and metadata.images:
                image_url = metadata.images[0].path
                self.logger.debug(
                    "Radio artwork found for '%s - %s': %s",
                    log_artist,
                    log_track,
                    source,
                )
                if "imageproxy" not in image_url:
                    await self.mass.cache.set(
                        key=cache_key,
                        data=image_url,
                        expiration=CACHE_EXPIRATION_RADIO_ARTWORK,
                        category=CACHE_CATEGORY_RADIO_ARTWORK,
                    )
            else:
                self.logger.debug(
                    "Radio artwork for '%s - %s': not found",
                    log_artist,
                    log_track,
                )
                await self.mass.cache.set(
                    key=cache_key,
                    data="",
                    expiration=CACHE_EXPIRATION_RADIO_ARTWORK_MISS,
                    category=CACHE_CATEGORY_RADIO_ARTWORK,
                )
        except ProviderUnavailableError, ResourceTemporarilyUnavailable, InvalidDataError:
            pass

        return image_url or fallback_image_url, corrected_artist, corrected_track

    async def update_radio_stream_artwork(self, streamdetails: StreamDetails) -> None:
        """
        Fetch and update radio stream artwork.

        :param streamdetails: StreamDetails to update with artwork.
        """
        if not self.mass.config.get_raw_core_config_value(
            self.domain, CONF_ENABLE_RADIO_METADATA_LOOKUP, True
        ):
            return
        if not streamdetails.stream_metadata:
            return
        if not streamdetails.stream_metadata.artist or not streamdetails.stream_metadata.title:
            return

        try:
            metadata = streamdetails.stream_metadata
            fallback_url = metadata.image_url
            original_artist = metadata.artist
            original_title = metadata.title
            if not original_artist or not original_title:
                return
            album = metadata.album
            image_url, corrected_artist, corrected_track = await self.get_image_url_by_name(
                artist_name=original_artist,
                track_name=original_title,
                fallback_image_url=fallback_url,
                album_name=album,
            )
            feed_is_low_resolution = bool(
                fallback_url and await self._is_low_resolution_artwork(fallback_url)
            )
            itunes_image_url = None
            if feed_is_low_resolution:
                itunes_image_url = await self._get_itunes_artwork_by_name(
                    original_artist, original_title, album
                )
            # Use corrected artist/track for logging if metadata was swapped
            final_artist = corrected_artist or original_artist
            final_title = corrected_track or original_title
            # Prefer station art at normal resolution. If it is small, use an
            # exact iTunes song match when available; otherwise retain and
            # upconvert the station image. Without station art, image_url already
            # prefers the exact iTunes song lookup before broader providers.
            station_logo = self.get_radio_stream_station_image(streamdetails)
            feed_art = fallback_url if fallback_url != station_logo else None
            final_image_url = itunes_image_url or feed_art or image_url or fallback_url
            if feed_is_low_resolution and not itunes_image_url and feed_art:
                final_image_url = self._upconvert_radio_artwork(feed_art)
            if streamdetails.stream_metadata is not metadata:
                return
            if (
                final_image_url != fallback_url
                or final_artist != original_artist
                or final_title != original_title
            ):
                # replace() rather than a fresh StreamMetadata: only the three
                # fields looked up here were corrected, and rebuilding the object
                # silently dropped every other one a provider had filled in --
                # duration and elapsed_time among them, which is what the player
                # progress bar is drawn from.
                streamdetails.stream_metadata = replace(
                    metadata,
                    title=final_title,
                    artist=final_artist,
                    image_url=final_image_url,
                )
                streamdetails.stream_metadata_last_updated = time()
                if streamdetails.queue_id:
                    self.mass.player_queues.signal_update(streamdetails.queue_id)
        except MusicAssistantError:
            pass

    async def _get_itunes_artwork_by_name(
        self, artist_name: str, track_name: str, album_name: str | None = None
    ) -> str | None:
        """Return exact artist/track artwork from Apple's public iTunes catalog."""
        clean_track, _ = parse_title_and_version(track_name, strip_for_search=True)
        key = f"itunes|{artist_name.casefold()}|{clean_track.casefold()}|{album_name or ''}"
        cached = await self.mass.cache.get(key=key, category=CACHE_CATEGORY_RADIO_ARTWORK)
        if cached is not None:
            return cached or None
        try:
            async with (
                ITunesArtworkMetadataProvider.throttler.acquire(),
                self.mass.http_session.get(
                    "https://itunes.apple.com/search",
                    params={"term": f"{artist_name} {clean_track}", "entity": "song", "limit": 10},
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as response,
            ):
                if response.status in (403, 429):
                    ITunesArtworkMetadataProvider.throttler.set_cooldown(
                        parse_retry_after(response.headers.get("Retry-After")) or 60
                    )
                    return None
                response.raise_for_status()
                results = (await response.json(content_type=None)).get("results", [])
        except (aiohttp.ClientError, TimeoutError, ValueError, MusicAssistantError) as err:
            self.logger.debug("iTunes radio artwork lookup failed: %s", err)
            return None

        artist_key = create_safe_string(artist_name)
        track_key = create_safe_string(clean_track)
        matches = [
            item
            for item in results
            if create_safe_string(item.get("artistName", "")) == artist_key
            and create_safe_string(
                parse_title_and_version(item.get("trackName", ""), strip_for_search=True)[0]
            )
            == track_key
            and item.get("artworkUrl100")
        ]
        if album_name and len(matches) > 1:
            album_key = create_safe_string(album_name)
            matches.sort(
                key=lambda item: create_safe_string(item.get("collectionName", "")) != album_key
            )
        image = (
            str(matches[0]["artworkUrl100"]).replace("100x100bb", "600x600bb") if matches else ""
        )
        await self.mass.cache.set(
            key=key,
            data=image,
            expiration=CACHE_EXPIRATION_RADIO_ARTWORK
            if image
            else CACHE_EXPIRATION_RADIO_ARTWORK_MISS,
            category=CACHE_CATEGORY_RADIO_ARTWORK,
        )
        return image or None

    async def _is_low_resolution_artwork(self, image_url: str | None) -> bool:
        """
        Return whether a radio artwork source is smaller than the player target.

        A failed probe is treated as unknown rather than low resolution so a
        station's exact now-playing artwork is never replaced merely because its
        CDN is temporarily unavailable.

        :param image_url: Remote or imageproxy URL to inspect.
        """
        if not image_url:
            return False
        try:
            image_data = await get_image_data(self.mass, image_url, RADIO_ARTWORK_IMAGE_PROVIDER)
            dimensions = await asyncio.to_thread(self._get_image_dimensions, image_data)
        except AttributeError, FileNotFoundError, MusicAssistantError, OSError:
            return False
        if dimensions is None:
            return False
        return min(dimensions) < RADIO_ARTWORK_TARGET_SIZE

    @staticmethod
    def _get_image_dimensions(image_data: bytes) -> tuple[int, int] | None:
        """Return raster artwork dimensions, or ``None`` for vector/unknown data."""
        if is_svg_data(image_data):
            return None
        try:
            with Image.open(BytesIO(image_data)) as image:
                return image.size
        except UnidentifiedImageError, OSError:
            return None

    def _upconvert_radio_artwork(self, image_url: str) -> str:
        """Return a 512px imageproxy URL for a small radio artwork source."""
        return self.get_image_url(
            MediaItemImage(
                type=ImageType.THUMB,
                path=image_url,
                provider=RADIO_ARTWORK_IMAGE_PROVIDER,
                remotely_accessible=True,
            ),
            size=RADIO_ARTWORK_TARGET_SIZE,
        )

    @staticmethod
    def _prioritize_release_groups(
        release_groups: list[MusicBrainzReleaseGroup], album_name: str
    ) -> list[MusicBrainzReleaseGroup]:
        """
        Return the release groups reordered with album-name matches first.

        :param release_groups: Release groups to reorder.
        :param album_name: Album name announced in the stream metadata.
        """
        announced = create_safe_string(album_name)
        if not announced or len(release_groups) < 2:
            return release_groups

        # loose substring match either way, so an original album still wins when the
        # station announces a compilation whose title embeds the original album name
        def matches(release_group: MusicBrainzReleaseGroup) -> bool:
            title = create_safe_string(release_group.title)
            return bool(title) and (title in announced or announced in title)

        return sorted(release_groups, key=lambda rg: not matches(rg))

    async def _get_release_group_artwork(
        self, mb_release_group: MusicBrainzReleaseGroup
    ) -> tuple[MediaItemMetadata, str] | None:
        """
        Try to get thumb artwork for a release group from metadata providers.

        :param mb_release_group: MusicBrainz release group to look up.
        :returns: Tuple of (metadata, provider_name) or None if not found.
        """
        self.logger.debug(
            "Looking up artwork for release group '%s' (mbid: %s)",
            mb_release_group.title,
            mb_release_group.id,
        )
        # Create a minimal Album object to pass the MusicBrainz release group ID
        # to metadata providers for artwork lookup.
        temp_album = Album(
            item_id="temp",
            provider="temp",
            name=mb_release_group.title,
            provider_mappings=set(),
        )
        temp_album.add_external_id(ExternalID.MB_RELEASEGROUP, mb_release_group.id)
        if mb_release_group.barcode:
            temp_album.add_external_id(ExternalID.BARCODE, mb_release_group.barcode)
        for provider in self.providers:
            if ProviderFeature.ALBUM_METADATA not in provider.supported_features:
                continue
            try:
                if metadata := await provider.get_album_metadata(temp_album):
                    if thumb := self._get_thumb_image(metadata):
                        return thumb, provider.name
            except (
                ProviderUnavailableError,
                ResourceTemporarilyUnavailable,
                RetriesExhausted,
                InvalidDataError,
            ):
                pass
        return None

    async def _search_musicbrainz_with_variants(
        self,
        musicbrainz: MusicbrainzProvider,
        artist_name: str,
        track_name: str,
    ) -> tuple[Any, bool]:
        """
        Search MusicBrainz with fallback variants (swapped, without 'The').

        :param musicbrainz: MusicBrainz provider instance.
        :param artist_name: Artist name to search for.
        :param track_name: Track name to search for.
        :returns: Tuple of (mb_result, swapped) where swapped indicates artist/track were reversed.
        """
        # Try original order
        mb_result = await musicbrainz.get_release_group_by_track_name(artist_name, track_name)
        if mb_result:
            return mb_result, False

        # Try swapped (some stations send "Track - Artist")
        self.logger.debug(
            "No MusicBrainz match for '%s - %s', trying swapped",
            artist_name,
            track_name,
        )
        mb_result = await musicbrainz.get_release_group_by_track_name(track_name, artist_name)
        if mb_result:
            return mb_result, True

        # Try without "The " prefix
        artist_no_the = artist_name[4:] if artist_name.lower().startswith("the ") else None
        track_no_the = track_name[4:] if track_name.lower().startswith("the ") else None

        if artist_no_the:
            self.logger.debug(
                "No match, trying without 'The': '%s - %s'", artist_no_the, track_name
            )
            mb_result = await musicbrainz.get_release_group_by_track_name(artist_no_the, track_name)
            if mb_result:
                return mb_result, False

        if track_no_the:
            self.logger.debug(
                "No match, trying swapped without 'The': '%s - %s'", track_no_the, artist_name
            )
            mb_result = await musicbrainz.get_release_group_by_track_name(track_no_the, artist_name)
            if mb_result:
                return mb_result, True

        return None, False

    def _get_thumb_image(self, metadata: MediaItemMetadata) -> MediaItemMetadata | None:
        """
        Extract only THUMB type image from metadata.

        Returns new metadata with only the thumb image, or None if no thumb found.
        Used for radio artwork where we specifically need artist/album thumbnails,
        not logos or banners.

        :param metadata: Metadata to extract thumb from.
        """
        if not metadata.images:
            return None
        for img in metadata.images:
            if img.type != ImageType.THUMB:
                continue
            if img.remotely_accessible:
                return MediaItemMetadata(images=UniqueList([img]))
            # a local file reaches the stream only through the image proxy
            proxied = MediaItemImage(
                type=ImageType.THUMB,
                path=self.get_image_url(img, prefer_proxy=True),
                provider="library",
                remotely_accessible=True,
            )
            return MediaItemMetadata(images=UniqueList([proxied]))
        return None

    async def _get_library_track_metadata(
        self, artist_name: str, track_name: str
    ) -> MediaItemMetadata | None:
        """
        Search library for matching track and return its metadata.

        :param artist_name: Artist name to match.
        :param track_name: Track title to match.
        """
        try:
            search_query = f"{artist_name} {track_name}"
            library_tracks = await self.mass.music.tracks.search(search_query, "library", limit=5)
            for track in library_tracks:
                if not self._match_artist_name(artist_name, track.artists):
                    continue
                if not compare_strings(track_name, track.name, strict=False):
                    continue
                if image_url := await self._get_library_item_thumb(track):
                    return MediaItemMetadata(
                        images=UniqueList(
                            [
                                MediaItemImage(
                                    type=ImageType.THUMB,
                                    path=image_url,
                                    provider="library",
                                    remotely_accessible=True,
                                )
                            ]
                        )
                    )
        except InvalidDataError:
            pass
        return None

    async def _get_library_artist_metadata(self, artist_name: str) -> MediaItemMetadata | None:
        """
        Search library for matching artist and return its metadata.

        :param artist_name: Artist name to match.
        """
        try:
            library_artists = await self.mass.music.artists.search(artist_name, "library", limit=5)
            for artist in library_artists:
                if not compare_strings(artist_name, artist.name, strict=False):
                    continue
                if artist.metadata and artist.metadata.images:
                    for img in artist.metadata.images:
                        if img.type == ImageType.THUMB:
                            return MediaItemMetadata(
                                images=UniqueList(
                                    [
                                        MediaItemImage(
                                            type=ImageType.THUMB,
                                            path=self.get_image_url(img, prefer_proxy=True),
                                            provider="library",
                                            remotely_accessible=True,
                                        )
                                    ]
                                )
                            )
        except InvalidDataError:
            pass
        return None

    def _match_artist_name(self, search_name: str, artists: list[Artist | ItemMapping]) -> bool:
        """
        Check if any artist matches the search name.

        :param search_name: Artist name to search for.
        :param artists: List of artists to check against.
        """
        for artist in artists:
            if compare_strings(search_name, artist.name, strict=False):
                return True
            # Handle "The" prefix variations
            if compare_strings(f"The {search_name}", artist.name, strict=False):
                return True
            if artist.name.lower().startswith("the "):
                if compare_strings(search_name, artist.name[4:], strict=False):
                    return True
        return False

    async def _get_library_item_thumb(self, track: Track) -> str | None:
        """
        Get image URL for library track with fallback: track -> album -> artist.

        :param track: Track to get image for.
        """
        # Try track image (which prefers the image of its album)
        if image := track.image:
            return self.get_image_url(image, prefer_proxy=True)

        # Try album image
        if track.album:
            album = track.album
            if isinstance(album, ItemMapping):
                try:
                    full_album = await self.mass.music.albums.get_library_item(album.item_id)
                    if full_album and full_album.metadata and full_album.metadata.images:
                        for img in full_album.metadata.images:
                            if img.type == ImageType.THUMB:
                                return self.get_image_url(img, prefer_proxy=True)
                except MediaNotFoundError:
                    pass
            elif isinstance(album, Album) and album.metadata and album.metadata.images:
                for img in album.metadata.images:
                    if img.type == ImageType.THUMB:
                        return self.get_image_url(img, prefer_proxy=True)

        # Try artist image
        for artist in track.artists:
            if isinstance(artist, ItemMapping):
                try:
                    full_artist = await self.mass.music.artists.get_library_item(artist.item_id)
                    if full_artist and full_artist.metadata and full_artist.metadata.images:
                        for img in full_artist.metadata.images:
                            if img.type == ImageType.THUMB:
                                return self.get_image_url(img, prefer_proxy=True)
                except MediaNotFoundError:
                    pass
            elif isinstance(artist, Artist) and artist.metadata and artist.metadata.images:
                for img in artist.metadata.images:
                    if img.type == ImageType.THUMB:
                        return self.get_image_url(img, prefer_proxy=True)

        return None
