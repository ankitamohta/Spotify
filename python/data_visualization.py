"""Matplotlib visualizations for the Spotify analysis project."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from utils import python_output_dir


plt.style.use("seaborn-v0_8-whitegrid")


def _prepare_output_dir(output_dir: Path | None = None) -> Path:
    """Ensure the chart output directory exists."""

    directory = output_dir or python_output_dir()
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _save_figure(fig: plt.Figure, filename: str, output_dir: Path | None = None) -> Path:
    """Save a figure as a PNG and close it to free memory."""

    directory = _prepare_output_dir(output_dir)
    path = directory / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _metric_bar_chart(metric_frame: pd.DataFrame, title: str, filename: str, output_dir: Path | None = None) -> Path:
    """Plot a single-metric bar chart used for KPI cards."""

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(metric_frame["metric"], metric_frame["value"], color="#1DB954")
    ax.set_title(title)
    ax.set_ylabel("Value")
    ax.tick_params(axis="x", rotation=20)
    for index, value in enumerate(metric_frame["value"]):
        ax.text(index, value, f"{value:.2f}" if isinstance(value, float) else f"{value}", ha="center", va="bottom")
    return _save_figure(fig, filename, output_dir)


def plot_total_tracks(metric_frame: pd.DataFrame, output_dir: Path | None = None) -> Path:
    """Plot total track volume."""

    return _metric_bar_chart(metric_frame, "Total Tracks", "01_total_tracks.png", output_dir)


def plot_total_unique_artists(metric_frame: pd.DataFrame, output_dir: Path | None = None) -> Path:
    """Plot total unique artists."""

    return _metric_bar_chart(metric_frame, "Total Unique Artists", "02_total_unique_artists.png", output_dir)


def plot_average_track_popularity(metric_frame: pd.DataFrame, output_dir: Path | None = None) -> Path:
    """Plot the average popularity KPI."""

    return _metric_bar_chart(metric_frame, "Average Track Popularity", "03_average_track_popularity.png", output_dir)


def plot_explicit_track_share(metric_frame: pd.DataFrame, output_dir: Path | None = None) -> Path:
    """Plot the explicit-track share as a pie chart."""

    value = float(metric_frame["value"].iloc[0])
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.pie([value, 100 - value], labels=["Explicit", "Not Explicit"], autopct="%1.1f%%", colors=["#E63946", "#A8DADC"])
    ax.set_title("Explicit Track Share")
    return _save_figure(fig, "04_explicit_track_share.png", output_dir)


def plot_average_duration(metric_frame: pd.DataFrame, output_dir: Path | None = None) -> Path:
    """Plot the average duration KPI."""

    return _metric_bar_chart(metric_frame, "Average Track Duration (Minutes)", "05_average_duration.png", output_dir)


def plot_tracks_released_by_year(frame: pd.DataFrame, output_dir: Path | None = None) -> Path:
    """Plot the number of tracks released by year."""

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(frame["release_year"], frame["track_count"], color="#457B9D", linewidth=2.5, marker="o")
    ax.set_title("Tracks Released by Year")
    ax.set_xlabel("Release Year")
    ax.set_ylabel("Track Count")
    ax.tick_params(axis="x", rotation=45)
    return _save_figure(fig, "06_tracks_released_by_year.png", output_dir)


def plot_average_popularity_by_year(frame: pd.DataFrame, output_dir: Path | None = None) -> Path:
    """Plot average popularity by year."""

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(frame["release_year"], frame["average_popularity"], color="#F4A261", linewidth=2.5, marker="o")
    ax.set_title("Average Popularity by Year")
    ax.set_xlabel("Release Year")
    ax.set_ylabel("Average Popularity")
    ax.tick_params(axis="x", rotation=45)
    return _save_figure(fig, "07_average_popularity_by_year.png", output_dir)


def plot_rolling_12m_average_popularity(frame: pd.DataFrame, output_dir: Path | None = None) -> Path:
    """Plot rolling 12-month average popularity based on `release_date`."""

    df = frame.copy()
    if "release_date" not in df.columns:
        raise ValueError("Dataframe must include 'release_date' for rolling plots")
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
    monthly = df.set_index("release_date").resample("ME")["popularity"].mean().dropna()
    rolling = monthly.rolling(window=12, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(rolling.index.to_period("M").to_timestamp(), rolling.values, color="#1DB954", linewidth=2.5)
    ax.set_title("Rolling 12-Month Average Popularity")
    ax.set_xlabel("Month")
    ax.set_ylabel("Average Popularity")
    ax.tick_params(axis="x", rotation=45)
    return _save_figure(fig, "16_rolling_12m_avg_popularity.png", output_dir)


def plot_rolling_12m_tracks(frame: pd.DataFrame, output_dir: Path | None = None) -> Path:
    """Plot rolling 12-month track counts based on `release_date`."""

    df = frame.copy()
    if "release_date" not in df.columns:
        raise ValueError("Dataframe must include 'release_date' for rolling plots")
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
    monthly_counts = df.set_index("release_date").resample("ME").size()
    rolling_counts = monthly_counts.rolling(window=12, min_periods=1).sum()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(rolling_counts.index.to_period("M").to_timestamp(), rolling_counts.values, color="#264653", linewidth=2.5)
    ax.set_title("Rolling 12-Month Track Count")
    ax.set_xlabel("Month")
    ax.set_ylabel("Track Count (12M Rolling)")
    ax.tick_params(axis="x", rotation=45)
    return _save_figure(fig, "17_rolling_12m_tracks.png", output_dir)


def plot_popularity_yoy_pct(frame: pd.DataFrame, output_dir: Path | None = None) -> Path:
    """Plot year-over-year percent change in average popularity."""

    df = frame.copy()
    if "release_date" not in df.columns:
        raise ValueError("Dataframe must include 'release_date' for YoY plots")
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
    monthly = df.set_index("release_date").resample("ME")["popularity"].mean().dropna()
    yoy = monthly.pct_change(periods=12) * 100

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(yoy.index.to_period("M").to_timestamp(), yoy.values, color="#E76F51", linewidth=2.5)
    ax.set_title("YoY % Change in Avg Popularity (Monthly)")
    ax.set_xlabel("Month")
    ax.set_ylabel("YoY %")
    ax.axhline(0, color="#333", linewidth=0.8, linestyle="--")
    ax.tick_params(axis="x", rotation=45)
    return _save_figure(fig, "18_popularity_yoy_pct.png", output_dir)


def plot_top_artists(frame: pd.DataFrame, output_dir: Path | None = None) -> Path:
    """Plot the top artists by average popularity."""

    fig, ax = plt.subplots(figsize=(10, 6))
    labels = frame["artist_name"].fillna("Unknown")
    ax.barh(labels, frame["average_popularity"], color="#2A9D8F")
    ax.set_title("Top Artists by Average Popularity")
    ax.set_xlabel("Average Popularity")
    ax.set_ylabel("Artist")
    ax.invert_yaxis()
    return _save_figure(fig, "08_top_artists_by_average_popularity.png", output_dir)


def plot_bottom_artists(frame: pd.DataFrame, output_dir: Path | None = None) -> Path:
    """Plot the bottom artists by average popularity."""

    fig, ax = plt.subplots(figsize=(10, 6))
    labels = frame["artist_name"].fillna("Unknown")
    ax.barh(labels, frame["average_popularity"], color="#E76F51")
    ax.set_title("Bottom Artists by Average Popularity")
    ax.set_xlabel("Average Popularity")
    ax.set_ylabel("Artist")
    ax.invert_yaxis()
    return _save_figure(fig, "09_bottom_artists_by_average_popularity.png", output_dir)


def plot_genre_share(frame: pd.DataFrame, output_dir: Path | None = None) -> Path:
    """Plot primary-genre share by track count."""

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(frame["primary_genre"].fillna("Unknown"), frame["track_count"], color="#6C757D")
    ax.set_title("Track Count by Primary Genre")
    ax.set_xlabel("Primary Genre")
    ax.set_ylabel("Track Count")
    ax.tick_params(axis="x", rotation=45)
    return _save_figure(fig, "10_genre_share.png", output_dir)


def plot_popularity_variance_by_year(frame: pd.DataFrame, output_dir: Path | None = None) -> Path:
    """Plot popularity variability across release years."""

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(frame["release_year"], frame["popularity_std"], color="#8D99AE", linewidth=2.5, marker="o")
    ax.set_title("Popularity Standard Deviation by Year")
    ax.set_xlabel("Release Year")
    ax.set_ylabel("Popularity Standard Deviation")
    ax.tick_params(axis="x", rotation=45)
    return _save_figure(fig, "11_popularity_variance_by_year.png", output_dir)


def plot_audio_feature_summary(frame: pd.DataFrame, output_dir: Path | None = None) -> Path:
    """Plot average values for the core audio features."""

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(frame["feature"], frame["average_value"], color="#264653")
    ax.set_title("Average Audio Feature Values")
    ax.set_xlabel("Feature")
    ax.set_ylabel("Average Value")
    ax.tick_params(axis="x", rotation=45)
    return _save_figure(fig, "12_audio_feature_summary.png", output_dir)


def plot_audio_feature_correlation(frame: pd.DataFrame, output_dir: Path | None = None) -> Path:
    """Plot the correlation heatmap for the audio features."""

    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(frame.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(frame.columns)))
    ax.set_xticklabels(frame.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(frame.index)))
    ax.set_yticklabels(frame.index)
    ax.set_title("Audio Feature Correlation Heatmap")
    fig.colorbar(image, ax=ax, shrink=0.8)
    return _save_figure(fig, "13_audio_feature_correlation.png", output_dir)


def plot_release_month_distribution(frame: pd.DataFrame, output_dir: Path | None = None) -> Path:
    """Plot monthly release volume."""

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(frame["release_month"].astype(str), frame["track_count"], color="#9D4EDD")
    ax.set_title("Tracks Released by Month")
    ax.set_xlabel("Month")
    ax.set_ylabel("Track Count")
    return _save_figure(fig, "14_release_month_distribution.png", output_dir)


def plot_popularity_by_decade(frame: pd.DataFrame, output_dir: Path | None = None) -> Path:
    """Plot average popularity by release decade."""

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(frame["release_decade"].astype(str), frame["average_popularity"], color="#3A86FF", linewidth=2.5, marker="o")
    ax.set_title("Average Popularity by Decade")
    ax.set_xlabel("Release Decade")
    ax.set_ylabel("Average Popularity")
    return _save_figure(fig, "15_popularity_by_decade.png", output_dir)


def plot_summary_dashboard(kpis: Dict[str, pd.DataFrame], output_dir: Path | None = None) -> Path:
    """Build a dashboard-style figure combining several high-level KPI charts."""

    directory = _prepare_output_dir(output_dir)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    axes[0].bar(["Tracks"], [kpis["total_tracks"].loc[0, "value"]], color="#1DB954")
    axes[0].set_title("Total Tracks")

    axes[1].bar(["Artists"], [kpis["total_unique_artists"].loc[0, "value"]], color="#457B9D")
    axes[1].set_title("Unique Artists")

    year_counts = kpis["tracks_released_by_year"].tail(15)
    axes[2].plot(year_counts["release_year"], year_counts["track_count"], marker="o", color="#F4A261")
    axes[2].set_title("Tracks by Year")

    popularity_year = kpis["average_popularity_by_year"].tail(15)
    axes[3].plot(popularity_year["release_year"], popularity_year["average_popularity"], marker="o", color="#2A9D8F")
    axes[3].set_title("Popularity by Year")

    top_artists = kpis["top_artists_by_average_popularity"].head(5)
    axes[4].barh(top_artists["artist_name"], top_artists["average_popularity"], color="#E76F51")
    axes[4].set_title("Top Artists")
    axes[4].invert_yaxis()

    genre_share = kpis["genre_share_by_tracks"].head(6)
    axes[5].bar(genre_share["primary_genre"], genre_share["track_count"], color="#6C757D")
    axes[5].set_title("Genre Mix")
    axes[5].tick_params(axis="x", rotation=45)

    for axis in axes:
        axis.grid(True, alpha=0.2)

    fig.suptitle("Spotify Analysis Dashboard", fontsize=18)
    return _save_figure(fig, "00_summary_dashboard.png", directory)


def generate_all_visualizations(frame: pd.DataFrame, kpis: Dict[str, pd.DataFrame], output_dir: Path | None = None) -> Dict[str, Path]:
    """Generate and save every chart used in the project."""

    directory = _prepare_output_dir(output_dir)
    outputs = {
        "total_tracks": plot_total_tracks(kpis["total_tracks"], directory),
        "total_unique_artists": plot_total_unique_artists(kpis["total_unique_artists"], directory),
        "average_track_popularity": plot_average_track_popularity(kpis["average_track_popularity"], directory),
        "explicit_track_share": plot_explicit_track_share(kpis["explicit_track_share"], directory),
        "average_duration": plot_average_duration(kpis["average_duration_minutes"], directory),
        "tracks_released_by_year": plot_tracks_released_by_year(kpis["tracks_released_by_year"], directory),
        "average_popularity_by_year": plot_average_popularity_by_year(kpis["average_popularity_by_year"], directory),
        "top_artists_by_average_popularity": plot_top_artists(kpis["top_artists_by_average_popularity"], directory),
        "bottom_artists_by_average_popularity": plot_bottom_artists(kpis["bottom_artists_by_average_popularity"], directory),
        "genre_share": plot_genre_share(kpis["genre_share_by_tracks"], directory),
        "popularity_variance_by_year": plot_popularity_variance_by_year(kpis["popularity_variance_by_year"], directory),
        "audio_feature_summary": plot_audio_feature_summary(kpis["audio_feature_summary"], directory),
        "audio_feature_correlation": plot_audio_feature_correlation(kpis["audio_feature_correlation"], directory),
        "release_month_distribution": plot_release_month_distribution(kpis["release_month_distribution"], directory),
        "popularity_by_decade": plot_popularity_by_decade(kpis["popularity_by_decade"], directory),
        "summary_dashboard": plot_summary_dashboard(kpis, directory),
        "rolling_12m_avg_popularity": plot_rolling_12m_average_popularity(frame, directory),
        "rolling_12m_tracks": plot_rolling_12m_tracks(frame, directory),
        "popularity_yoy_pct": plot_popularity_yoy_pct(frame, directory),
    }
    return outputs


def main() -> None:
    """Generate visualizations from an existing cleaned dataset."""

    raise SystemExit(
        "Run this module from the notebook or call generate_all_visualizations(frame, kpis) after loading the cleaned dataset."
    )


if __name__ == "__main__":
    main()
