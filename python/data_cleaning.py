"""Cleaning pipeline for the Spotify track and artist dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from utils import (
    clean_text_series,
    first_non_empty,
    parse_list_value,
    powerbi_data_dir,
    processed_data_dir,
    raw_data_dir,
    read_csv_safe,
    read_json_safe,
    standardize_column_names,
    tableau_data_dir,
    to_datetime_series,
    to_numeric_series,
)


TRACK_COLUMNS = [
    "id",
    "name",
    "popularity",
    "duration_ms",
    "explicit",
    "artists",
    "id_artists",
    "release_date",
    "danceability",
    "energy",
    "key",
    "loudness",
    "mode",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "time_signature",
]

ARTIST_COLUMNS = ["id", "followers", "genres", "name", "popularity"]


def load_raw_data(data_directory: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    """Load the raw Spotify tracks, artists, and artist-network JSON files."""

    directory = data_directory or raw_data_dir()
    tracks_path = directory / "tracks.csv"
    artists_path = directory / "artists.csv"
    relationships_path = directory / "dict_artists.json"

    tracks = read_csv_safe(tracks_path, low_memory=False)
    artists = read_csv_safe(artists_path, low_memory=False)
    artist_network = read_json_safe(relationships_path)

    if not isinstance(artist_network, dict):
        raise ValueError("dict_artists.json must contain a JSON object keyed by artist id.")

    return tracks, artists, artist_network


def summarize_source_data(tracks: pd.DataFrame, artists: pd.DataFrame) -> None:
    """Print a lightweight inspection summary for the raw inputs."""

    print("Tracks shape:", tracks.shape)
    print("Tracks info:")
    tracks.info()
    print("Tracks dtypes:\n", tracks.dtypes.astype(str).to_string())
    print("Tracks describe:\n", tracks.describe(include="all").transpose().head(12).to_string())
    print("Artists shape:", artists.shape)
    print("Artists info:")
    artists.info()
    print("Artists dtypes:\n", artists.dtypes.astype(str).to_string())
    print("Artists describe:\n", artists.describe(include="all").transpose().head(12).to_string())


def _clip_series(series: pd.Series, lower_quantile: float = 0.01, upper_quantile: float = 0.99) -> pd.Series:
    """Clip numeric values to a quantile range while keeping row count unchanged."""

    lower = series.quantile(lower_quantile)
    upper = series.quantile(upper_quantile)
    return series.clip(lower=lower, upper=upper)


def clean_tracks(tracks: pd.DataFrame) -> pd.DataFrame:
    """Clean the track table and add release and artist helper columns."""

    cleaned = standardize_column_names(tracks)
    cleaned = cleaned.loc[:, [column for column in TRACK_COLUMNS if column in cleaned.columns]].copy()

    for column in ["id", "name", "artists", "id_artists", "release_date"]:
        if column in cleaned.columns:
            cleaned[column] = clean_text_series(cleaned[column])

    cleaned["release_date"] = to_datetime_series(cleaned["release_date"])
    cleaned["popularity"] = to_numeric_series(cleaned["popularity"]).astype("Int64")
    cleaned["duration_ms"] = to_numeric_series(cleaned["duration_ms"])
    cleaned["explicit"] = to_numeric_series(cleaned["explicit"]).fillna(0).astype("Int64")
    cleaned["tempo"] = to_numeric_series(cleaned["tempo"])
    cleaned["loudness"] = to_numeric_series(cleaned["loudness"])
    cleaned["danceability"] = to_numeric_series(cleaned["danceability"])
    cleaned["energy"] = to_numeric_series(cleaned["energy"])
    cleaned["speechiness"] = to_numeric_series(cleaned["speechiness"])
    cleaned["acousticness"] = to_numeric_series(cleaned["acousticness"])
    cleaned["instrumentalness"] = to_numeric_series(cleaned["instrumentalness"])
    cleaned["liveness"] = to_numeric_series(cleaned["liveness"])
    cleaned["valence"] = to_numeric_series(cleaned["valence"])
    cleaned["key"] = to_numeric_series(cleaned["key"]).astype("Int64")
    cleaned["mode"] = to_numeric_series(cleaned["mode"]).astype("Int64")
    cleaned["time_signature"] = to_numeric_series(cleaned["time_signature"]).astype("Int64")

    cleaned["artists_list"] = cleaned["artists"].map(parse_list_value)
    cleaned["id_artists_list"] = cleaned["id_artists"].map(parse_list_value)
    cleaned["artist_count"] = cleaned["id_artists_list"].map(len)
    cleaned["primary_artist_name"] = cleaned["artists_list"].map(first_non_empty)
    cleaned["primary_artist_id"] = cleaned["id_artists_list"].map(first_non_empty)

    cleaned = cleaned.dropna(subset=["id", "name", "release_date", "primary_artist_id"])
    cleaned = cleaned.drop_duplicates(subset=["id"], keep="first")

    cleaned["release_year"] = cleaned["release_date"].dt.year.astype("Int64")
    cleaned["release_month"] = cleaned["release_date"].dt.month.astype("Int64")
    cleaned["release_quarter"] = cleaned["release_date"].dt.to_period("Q").astype("string")
    cleaned["release_decade"] = (cleaned["release_year"] // 10 * 10).astype("Int64")
    cleaned["release_month_name"] = cleaned["release_date"].dt.month_name()
    cleaned["duration_minutes"] = (cleaned["duration_ms"] / 60000).round(2)
    cleaned["duration_ms_clean"] = _clip_series(cleaned["duration_ms"])
    cleaned["tempo_clean"] = _clip_series(cleaned["tempo"])
    cleaned["duration_minutes_clean"] = (cleaned["duration_ms_clean"] / 60000).round(2)
    cleaned["is_duration_outlier"] = cleaned["duration_ms"] != cleaned["duration_ms_clean"]
    cleaned["is_tempo_outlier"] = cleaned["tempo"] != cleaned["tempo_clean"]
    cleaned["explicit_label"] = cleaned["explicit"].map({0: "Not Explicit", 1: "Explicit"}).fillna("Unknown")
    cleaned["popularity_bucket"] = pd.cut(
        cleaned["popularity"].astype("float"),
        bins=[-1, 20, 40, 60, 80, 100],
        labels=["Very Low", "Low", "Medium", "High", "Very High"],
    )

    return cleaned.reset_index(drop=True)


def clean_artists(artists: pd.DataFrame, artist_network: dict[str, list[str]]) -> pd.DataFrame:
    """Clean the artist table and derive collaboration and genre helper columns."""

    cleaned = standardize_column_names(artists)
    cleaned = cleaned.loc[:, [column for column in ARTIST_COLUMNS if column in cleaned.columns]].copy()

    for column in ["id", "name", "genres"]:
        if column in cleaned.columns:
            cleaned[column] = clean_text_series(cleaned[column])

    cleaned["followers"] = to_numeric_series(cleaned["followers"])
    cleaned["popularity"] = to_numeric_series(cleaned["popularity"]).astype("Int64")

    cleaned["genres_list"] = cleaned["genres"].map(parse_list_value)
    cleaned["genre_count"] = cleaned["genres_list"].map(len)
    cleaned["primary_genre"] = cleaned["genres_list"].map(first_non_empty)
    cleaned["name"] = cleaned["name"].fillna("Unknown Artist")

    median_followers = cleaned["followers"].median()
    cleaned["followers"] = cleaned["followers"].fillna(median_followers)
    cleaned = cleaned.dropna(subset=["id"])
    cleaned = cleaned.drop_duplicates(subset=["id"], keep="first")

    cleaned["related_artist_count"] = cleaned["id"].map(lambda artist_id: len(artist_network.get(artist_id, [])))

    return cleaned.reset_index(drop=True)


def build_clean_dataset(tracks: pd.DataFrame, artists: pd.DataFrame, artist_network: dict[str, list[str]]) -> pd.DataFrame:
    """Merge the cleaned track and artist tables into a single analysis-ready dataset."""

    cleaned_tracks = clean_tracks(tracks)
    cleaned_artists = clean_artists(artists, artist_network)

    artist_lookup = cleaned_artists.rename(
        columns={
            "id": "artist_id",
            "name": "artist_name",
            "followers": "artist_followers",
            "popularity": "artist_popularity",
        }
    )

    merged = cleaned_tracks.merge(artist_lookup, how="left", left_on="primary_artist_id", right_on="artist_id")
    merged["artist_name"] = merged["artist_name"].fillna(merged["primary_artist_name"])
    merged["artist_followers"] = merged["artist_followers"].fillna(0)
    merged["artist_popularity"] = merged["artist_popularity"].fillna(0).astype("Int64")
    merged["primary_genre"] = merged["primary_genre"].fillna("Unknown")
    merged["genre_count"] = merged["genre_count"].fillna(0).astype("Int64")
    merged["related_artist_count"] = merged["related_artist_count"].fillna(0).astype("Int64")
    merged["artist_id"] = merged["artist_id"].fillna(merged["primary_artist_id"])

    selected_columns = [
        "id",
        "name",
        "artist_id",
        "artist_name",
        "primary_artist_id",
        "primary_artist_name",
        "artist_count",
        "artist_followers",
        "artist_popularity",
        "related_artist_count",
        "genres",
        "genres_list",
        "primary_genre",
        "genre_count",
        "popularity",
        "popularity_bucket",
        "duration_ms",
        "duration_ms_clean",
        "duration_minutes",
        "duration_minutes_clean",
        "explicit",
        "explicit_label",
        "artists",
        "id_artists",
        "release_date",
        "release_year",
        "release_month",
        "release_month_name",
        "release_quarter",
        "release_decade",
        "danceability",
        "energy",
        "key",
        "loudness",
        "tempo",
        "tempo_clean",
        "mode",
        "speechiness",
        "acousticness",
        "instrumentalness",
        "liveness",
        "valence",
        "time_signature",
        "is_duration_outlier",
        "is_tempo_outlier",
    ]

    existing_columns = [column for column in selected_columns if column in merged.columns]
    return merged.loc[:, existing_columns].reset_index(drop=True)


def save_cleaned_dataset(cleaned_data: pd.DataFrame) -> Path:
    """Persist the cleaned dataset and refresh the Tableau and Power BI source folders."""

    processed_path = processed_data_dir() / "cleaned_data.csv"
    cleaned_data.to_csv(processed_path, index=False)

    tableau_path = tableau_data_dir() / "cleaned_data.csv"
    powerbi_path = powerbi_data_dir() / "cleaned_data.csv"
    cleaned_data.to_csv(tableau_path, index=False)
    cleaned_data.to_csv(powerbi_path, index=False)

    return processed_path


def clean_and_save_data(data_directory: Path | None = None) -> pd.DataFrame:
    """Run the full cleaning workflow and return the cleaned analysis table."""

    tracks, artists, artist_network = load_raw_data(data_directory)
    summarize_source_data(tracks, artists)
    cleaned_data = build_clean_dataset(tracks, artists, artist_network)
    save_cleaned_dataset(cleaned_data)
    return cleaned_data


def main() -> None:
    """Execute the cleaning pipeline from the command line."""

    cleaned_data = clean_and_save_data()
    print(f"Cleaned dataset saved with shape {cleaned_data.shape}.")


if __name__ == "__main__":
    main()
