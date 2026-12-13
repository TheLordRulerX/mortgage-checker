"""Download the Kaggle HMDA dataset into the project's local data folder."""

from pathlib import Path
import shutil


DATASET_HANDLE = "shantanusharma/hmda-2022-nj"
DATA_FILENAME = "HMDA 2022 New Jersey.csv"


def download_dataset() -> Path:
    """Copy the dataset CSV into data/, unless the destination already exists."""
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"
    destination = data_dir / DATA_FILENAME

    if destination.exists():
        print(f"Dataset already exists: {destination}")
        return destination

    import kagglehub

    data_dir.mkdir(parents=True, exist_ok=True)
    download_dir = Path(kagglehub.dataset_download(DATASET_HANDLE))
    csv_files = sorted(download_dir.rglob("*.csv"))

    if len(csv_files) != 1:
        names = ", ".join(str(path.relative_to(download_dir)) for path in csv_files)
        raise RuntimeError(
            f"Expected one CSV in the Kaggle dataset, found {len(csv_files)}: {names}"
        )

    shutil.copy2(csv_files[0], destination)
    print(f"Copied dataset to: {destination}")
    return destination


if __name__ == "__main__":
    download_dataset()
