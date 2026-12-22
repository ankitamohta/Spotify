"""KPI definitions for the Spotify analysis project."""

from __future__ import annotations

from typing import Dict

import pandas as pd


def total_tracks(frame: pd.DataFrame) -> pd.DataFrame:
    """Total number of cleaned track records available for analysis."""

    return pd.DataFrame({"metric": ["total_tracks"], "value": [int(len(frame))]})


def total_unique_artists(frame: pd.DataFrame) -> pd.DataFrame:
    """Number of distinct primary artists represented in the dataset."""

    return pd.DataFrame({"metric": ["total_unique_artists"], "value": [int(frame["primary_artist_id"].nunique())]})


def average_track_popularity(frame: pd.DataFrame) -> pd.DataFrame:
    """Average Spotify popularity score across all cleaned tracks."""

    return pd.DataFrame({"metric": ["average_track_popularity"], "value": [round(frame["popularity"].mean(), 2)]})


def explicit_track_share(frame: pd.DataFrame) -> pd.DataFrame:
    """Share of tracks flagged as explicit."""

    share = frame["explicit"].astype(float).mean() * 100
    return pd.DataFrame({"metric": ["explicit_track_share_pct"], "value": [round(share, 2)]})


def average_duration_minutes(frame: pd.DataFrame) -> pd.DataFrame:
    """Average track duration in minutes."""

    return pd.DataFrame({"metric": ["average_duration_minutes"], "value": [round(frame["duration_minutes_clean"].mean(), 2)]})


def tracks_released_by_year(frame: pd.DataFrame) -> pd.DataFrame:
    """Yearly release volume for time-series trend analysis."""

    result = frame.groupby("release_year", dropna=True).agg(track_count=("id", "count")).reset_index()
    return result.sort_values("release_year").reset_index(drop=True)


def average_popularity_by_year(frame: pd.DataFrame) -> pd.DataFrame:
    """Average track popularity for each release year."""

    result = frame.groupby("release_year", dropna=True).agg(average_popularity=("popularity", "mean")).reset_index()
    return result.sort_values("release_year").reset_index(drop=True)


def top_artists_by_average_popularity(frame: pd.DataFrame, top_n: int = 10, min_tracks: int = 10) -> pd.DataFrame:
    """Top artists by average track popularity with a minimum track-count filter."""

    grouped = (
        frame.groupby(["primary_artist_id", "artist_name"], dropna=True)
        .agg(track_count=("id", "count"), average_popularity=("popularity", "mean"))
        .reset_index()
    )
    filtered = grouped.loc[grouped["track_count"] >= min_tracks].sort_values(
        ["average_popularity", "track_count"], ascending=[False, False]
    )
    return filtered.head(top_n).reset_index(drop=True)


def bottom_artists_by_average_popularity(frame: pd.DataFrame, bottom_n: int = 10, min_tracks: int = 10) -> pd.DataFrame:
    """Bottom artists by average track popularity with a minimum track-count filter."""

    grouped = (
        frame.groupby(["primary_artist_id", "artist_name"], dropna=True)
        .agg(track_count=("id", "count"), average_popularity=("popularity", "mean"))
        .reset_index()
    )
    filtered = grouped.loc[grouped["track_count"] >= min_tracks].sort_values(
        ["average_popularity", "track_count"], ascending=[True, False]
    )
    return filtered.head(bottom_n).reset_index(drop=True)


def genre_share_by_tracks(frame: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Share of tracks by primary genre."""

    genre_counts = frame["primary_genre"].fillna("Unknown").value_counts(dropna=False).head(top_n)
    result = genre_counts.rename_axis("primary_genre").reset_index(name="track_count")
    result["share_pct"] = (result["track_count"] / result["track_count"].sum() * 100).round(2)
    return result


def popularity_variance_by_year(frame: pd.DataFrame) -> pd.DataFrame:
    """Popularity volatility by release year."""

    result = frame.groupby("release_year", dropna=True).agg(popularity_std=("popularity", "std")).reset_index()
    return result.sort_values("release_year").reset_index(drop=True)


def audio_feature_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Average values for the core Spotify audio features."""

    features = [
        "danceability",
        "energy",
        "speechiness",
        "acousticness",
        "instrumentalness",
        "liveness",
        "valence",
        "tempo_clean",
        "loudness",
    ]
    available = [feature for feature in features if feature in frame.columns]
    summary = frame[available].mean(numeric_only=True).round(4).reset_index()
    summary.columns = ["feature", "average_value"]
    return summary


def audio_feature_correlation(frame: pd.DataFrame) -> pd.DataFrame:
    """Correlation matrix for the main numerical audio features."""

    features = [
        "danceability",
        "energy",
        "speechiness",
        "acousticness",
        "instrumentalness",
        "liveness",
        "valence",
        "tempo_clean",
        "loudness",
        "popularity",
    ]
    available = [feature for feature in features if feature in frame.columns]
    return frame[available].corr().round(3)


def release_month_distribution(frame: pd.DataFrame) -> pd.DataFrame:
    """Track release volume by calendar month."""

    result = frame.groupby("release_month", dropna=True).agg(track_count=("id", "count")).reset_index()
    return result.sort_values("release_month").reset_index(drop=True)


def popularity_by_decade(frame: pd.DataFrame) -> pd.DataFrame:
    """Average popularity by release decade."""

    result = frame.groupby("release_decade", dropna=True).agg(average_popularity=("popularity", "mean")).reset_index()
    return result.sort_values("release_decade").reset_index(drop=True)


def compute_all_kpis(frame: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Compute the full KPI suite used by the notebook and visualizations."""

    return {
        "total_tracks": total_tracks(frame),
        "total_unique_artists": total_unique_artists(frame),
        "average_track_popularity": average_track_popularity(frame),
        "explicit_track_share": explicit_track_share(frame),
        "average_duration_minutes": average_duration_minutes(frame),
        "tracks_released_by_year": tracks_released_by_year(frame),
        "average_popularity_by_year": average_popularity_by_year(frame),
        "top_artists_by_average_popularity": top_artists_by_average_popularity(frame),
        "bottom_artists_by_average_popularity": bottom_artists_by_average_popularity(frame),
        "genre_share_by_tracks": genre_share_by_tracks(frame),
        "popularity_variance_by_year": popularity_variance_by_year(frame),
        "audio_feature_summary": audio_feature_summary(frame),
        "audio_feature_correlation": audio_feature_correlation(frame),
        "release_month_distribution": release_month_distribution(frame),
        "popularity_by_decade": popularity_by_decade(frame),
    }
