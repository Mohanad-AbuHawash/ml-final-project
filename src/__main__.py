from src import fetch_data, ingest


def main() -> None:
    fetch_data.run()
    ingest.run()


if __name__ == "__main__":
    main()