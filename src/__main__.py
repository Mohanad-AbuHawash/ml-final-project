from src import fetch_data, ingest, preprocess, train


def main() -> None:
    fetch_data.run()
    ingest.run()
    preprocess.run()
    train.run()


if __name__ == "__main__":
    main()