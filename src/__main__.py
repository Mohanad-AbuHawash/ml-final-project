from src import fetch_data, ingest, preprocess, train, evaluate


def main() -> None:
    fetch_data.run()
    ingest.run()
    preprocess.run()
    train.run()
    evaluate.run()


if __name__ == "__main__":
    main()