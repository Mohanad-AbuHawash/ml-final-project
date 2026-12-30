from src import fetch_data, ingest, preprocess


def main() -> None:
    fetch_data.run()
    ingest.run()
    preprocess.run()


if __name__ == "__main__":
    main()