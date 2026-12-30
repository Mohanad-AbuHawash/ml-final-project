# CE377 Machine Learning Final Project

## run instructions 

### First Make sure to download the needed dependencies 
```
pip install -r requirements.txt
```

### Then run the scripts 
```
python -m src
```

### Then open the web app 
```
uvicorn src.api:app --reload
```

### Web UI: 
```
http://127.0.0.1:8000/
```

# 1. Dataset
- **Source:** Kaggle, *100,000 UK Used Car Data set* by adityadesai13
- **Link:** https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes
- **Content:** UK used car listings, one CSV file per brand, prices in pounds (£)

