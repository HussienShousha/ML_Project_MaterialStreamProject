


Install Dependencies:
pip install -r requirements.txt
If you installed a new library, run:
pip freeze > requirements.txt


when you run any file use that:

python <any file>.py

first of all download dataset from pdf of project and then put it in project folder,
create two folders at first at project root called <features> and <augmented_dataset>
run those files in order:

cd PreProcessing_DataSet

python data_augmentation.py

python feature_extraction.py => that will generate two files in folder features first one: features.npy  and second one: labels.npy and those files will be used and loaded to algo

cd ..

if you need to try knn algo:


cd ML_Algorithms

python knn_algo.py


