"""Tests for the RadioArtworkMixin name-matching helpers on MetaDataController."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from music_assistant_models.enums import ImageType, MediaType
from music_assistant_models.media_items import (
    Artist,
    AudioFormat,
    ItemMapping,
    MediaItemImage,
    MediaItemMetadata,
)
from music_assistant_models.streamdetails import StreamDetails, StreamMetadata
from music_assistant_models.unique_list import UniqueList

from music_assistant.controllers.metadata import MetaDataController
from music_assistant.providers.musicbrainz import MusicBrainzReleaseGroup


def _artist(name: str) -> Artist | ItemMapping:
    """Build a minimal artist ItemMapping with the given name."""
    return ItemMapping(item_id=name, provider="library", name=name)


def _release_group(title: str) -> MusicBrainzReleaseGroup:
    """Build a minimal release group with the given title."""
    return MusicBrainzReleaseGroup(id=title, title=title)


def _controller() -> MetaDataController:
    """Create a bare MetaDataController without running __init__."""
    return MetaDataController.__new__(MetaDataController)


class TestNormalizeRadioArtistName:
    """`normalize_radio_artist_name` flips "Last, First" while sparing edge cases."""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("Squier, Billy", "Billy Squier"),
            ("Beatles, The", "The Beatles"),
            ("Billy Joel", "Billy Joel"),
            ("Billy_Squier", "Billy Squier"),
            ("Lipps, Inc.", "Lipps, Inc."),
            ("Portugal, The Man", "Portugal, The Man"),
            ("Crosby, Stills & Nash", "Crosby, Stills & Nash"),
            ("Crosby, Stills and Nash", "Crosby, Stills and Nash"),
            ("hello, goodbye", "hello, goodbye"),
        ],
    )
    def test_normalize(self, raw: str, expected: str) -> None:
        """Each raw radio artist string normalizes to the expected display form."""
        assert MetaDataController.normalize_radio_artist_name(raw) == expected


class TestMatchArtistName:
    """`_match_artist_name` matches names directly and across "The" prefix variants."""

    def test_exact_match(self) -> None:
        """An exact name matches."""
        ctrl = _controller()
        assert ctrl._match_artist_name("Billy Squier", [_artist("Billy Squier")]) is True

    def test_the_prefix_on_library_artist(self) -> None:
        """A search without "The" matches a library artist that carries the prefix."""
        ctrl = _controller()
        assert ctrl._match_artist_name("Beatles", [_artist("The Beatles")]) is True

    def test_no_match(self) -> None:
        """Unrelated names do not match."""
        ctrl = _controller()
        assert ctrl._match_artist_name("Madonna", [_artist("Prince")]) is False

    def test_empty_artist_list(self) -> None:
        """No artists means no match."""
        ctrl = _controller()
        assert ctrl._match_artist_name("Anyone", []) is False


class TestGetThumbImage:
    """`_get_thumb_image` extracts only the THUMB image from metadata."""

    def test_returns_only_thumb(self) -> None:
        """A THUMB image is returned in isolation, dropping other image types."""
        ctrl = _controller()
        thumb = MediaItemImage(type=ImageType.THUMB, path="thumb.jpg", provider="theaudiodb")
        fanart = MediaItemImage(type=ImageType.FANART, path="fanart.jpg", provider="theaudiodb")
        metadata = MediaItemMetadata(images=UniqueList([fanart, thumb]))
        result = ctrl._get_thumb_image(metadata)
        assert result is not None
        assert result.images is not None
        assert list(result.images) == [thumb]

    def test_returns_none_without_thumb(self) -> None:
        """Metadata with only non-THUMB images yields None."""
        ctrl = _controller()
        fanart = MediaItemImage(type=ImageType.FANART, path="fanart.jpg", provider="theaudiodb")
        metadata = MediaItemMetadata(images=UniqueList([fanart]))
        assert ctrl._get_thumb_image(metadata) is None

    def test_returns_none_without_images(self) -> None:
        """Metadata without any images yields None."""
        ctrl = _controller()
        assert ctrl._get_thumb_image(MediaItemMetadata()) is None


class TestPrioritizeReleaseGroups:
    """`_prioritize_release_groups` floats announced-album matches to the front."""

    def test_matching_album_moves_first(self) -> None:
        """The release group whose title matches the announced album sorts first."""
        groups = [_release_group("Some Album"), _release_group("Greatest Hits")]
        result = MetaDataController._prioritize_release_groups(groups, "Greatest Hits")
        assert [rg.title for rg in result] == ["Greatest Hits", "Some Album"]

    def test_announced_substring_of_title_matches(self) -> None:
        """A shorter announced album still matches a longer release-group title."""
        groups = [_release_group("Some Album"), _release_group("Greatest Hits Vol. 1")]
        result = MetaDataController._prioritize_release_groups(groups, "Greatest Hits")
        assert result[0].title == "Greatest Hits Vol. 1"

    def test_title_substring_of_announced_matches(self) -> None:
        """A shorter release-group title still matches a longer announced album."""
        groups = [_release_group("Live in Tokyo"), _release_group("Hits")]
        result = MetaDataController._prioritize_release_groups(groups, "Greatest Hits")
        assert result[0].title == "Hits"

    def test_no_match_preserves_order(self) -> None:
        """Without any album match the original order is kept (stable sort)."""
        groups = [_release_group("First"), _release_group("Second")]
        result = MetaDataController._prioritize_release_groups(groups, "Unrelated")
        assert [rg.title for rg in result] == ["First", "Second"]

    def test_single_group_returned_unchanged(self) -> None:
        """A list with fewer than two groups short-circuits and is returned as-is."""
        groups = [_release_group("Only One")]
        result = MetaDataController._prioritize_release_groups(groups, "Only One")
        assert result is groups

    def test_album_normalizing_to_empty_returns_unchanged(self) -> None:
        """An album name that normalizes to an empty string leaves the order untouched."""
        groups = [_release_group("First"), _release_group("Second")]
        result = MetaDataController._prioritize_release_groups(groups, "!!!")
        assert result is groups


class TestUpdateRadioStreamArtwork:
    """A station's own now-playing artwork outranks the artist/track name lookup."""

    FEED_ART = "https://albumart.publicradio.org/mb/6a/6a3bd40d_e855.jpg"
    LOOKUP_ART = "https://coverartarchive.example/some-other-release.jpg"

    @staticmethod
    def _streamdetails(image_url: str | None) -> StreamDetails:
        """Radio streamdetails carrying a resolved now-playing song."""
        return StreamDetails(
            provider="test",
            item_id="station",
            audio_format=AudioFormat(),
            media_type=MediaType.RADIO,
            stream_metadata=StreamMetadata(
                title="Congo Square",
                artist="Sonny Landreth",
                album="South of I-10",
                image_url=image_url,
            ),
        )

    @staticmethod
    def _controller(
        found: str | None,
        corrected_artist: str | None = None,
        corrected_track: str | None = None,
    ) -> MetaDataController:
        """Build a controller whose name lookup returns a fixed result."""
        ctrl = _controller()
        ctrl.mass = SimpleNamespace(
            config=SimpleNamespace(get_raw_core_config_value=MagicMock(return_value=True)),
            player_queues=SimpleNamespace(signal_update=MagicMock()),
        )

        async def _lookup(**kwargs: str | None) -> tuple[str | None, str | None, str | None]:
            # Called by keyword only; mirrors the real helper's "or fallback" tail.
            return found or kwargs["fallback_image_url"], corrected_artist, corrected_track

        ctrl.get_image_url_by_name = _lookup
        return ctrl

    async def test_feed_artwork_survives_a_lookup_hit(self) -> None:
        """The lookup finding a different cover must not displace the feed's."""
        streamdetails = self._streamdetails(self.FEED_ART)
        await self._controller(self.LOOKUP_ART).update_radio_stream_artwork(streamdetails)
        assert streamdetails.stream_metadata.image_url == self.FEED_ART

    async def test_low_resolution_feed_artwork_uses_matching_itunes_art(self) -> None:
        """A matching iTunes cover replaces a low-resolution station image."""
        streamdetails = self._streamdetails(self.FEED_ART)
        ctrl = self._controller(self.LOOKUP_ART)
        ctrl._is_low_resolution_artwork = AsyncMock(return_value=True)
        ctrl._get_itunes_artwork_by_name = AsyncMock(return_value="https://itunes.example/cover.jpg")
        await ctrl.update_radio_stream_artwork(streamdetails)
        assert streamdetails.stream_metadata.image_url == "https://itunes.example/cover.jpg"

    async def test_low_resolution_feed_artwork_is_upconverted_without_a_lookup(self) -> None:
        """A small feed image still gets a consistent 512px proxy when no cover is found."""
        streamdetails = self._streamdetails(self.FEED_ART)
        ctrl = self._controller(None)
        ctrl._is_low_resolution_artwork = AsyncMock(return_value=True)
        ctrl._get_itunes_artwork_by_name = AsyncMock(return_value=None)
        ctrl.get_image_url = MagicMock(return_value="https://ma.example/imageproxy/upscaled")
        await ctrl.update_radio_stream_artwork(streamdetails)
        assert streamdetails.stream_metadata.image_url == "https://ma.example/imageproxy/upscaled"

    async def test_feed_artwork_survives_a_lookup_miss(self) -> None:
        """A lookup that finds nothing leaves the feed's artwork alone."""
        streamdetails = self._streamdetails(self.FEED_ART)
        await self._controller(None).update_radio_stream_artwork(streamdetails)
        assert streamdetails.stream_metadata.image_url == self.FEED_ART

    async def test_lookup_fills_the_gap_when_the_feed_gave_no_artwork(self) -> None:
        """Stations without a now-playing image still get the looked-up cover."""
        streamdetails = self._streamdetails(None)
        await self._controller(self.LOOKUP_ART).update_radio_stream_artwork(streamdetails)
        assert streamdetails.stream_metadata.image_url == self.LOOKUP_ART

    async def test_name_correction_still_applies_alongside_feed_artwork(self) -> None:
        """Swapped "Track - Artist" metadata is corrected without touching artwork."""
        streamdetails = self._streamdetails(self.FEED_ART)
        ctrl = self._controller(
            self.LOOKUP_ART, corrected_artist="Sonny Landreth", corrected_track="Congo Square"
        )
        streamdetails.stream_metadata.artist = "Congo Square"
        streamdetails.stream_metadata.title = "Sonny Landreth"
        await ctrl.update_radio_stream_artwork(streamdetails)
        assert streamdetails.stream_metadata.artist == "Sonny Landreth"
        assert streamdetails.stream_metadata.title == "Congo Square"
        assert streamdetails.stream_metadata.image_url == self.FEED_ART

    async def test_station_logo_metadata_never_reaches_the_lookup(self) -> None:
        """Providers set a station image with no artist; that must early-return."""
        streamdetails = self._streamdetails("https://example/station-logo.png")
        streamdetails.stream_metadata.artist = None
        await self._controller(self.LOOKUP_ART).update_radio_stream_artwork(streamdetails)
        assert streamdetails.stream_metadata.image_url == "https://example/station-logo.png"
