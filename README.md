# Mining Massive Data Sets: Anomaly Detection

What the project does

This project compares four anomaly detection algorithms: Isolation Forest,knn, ECOD and Autoencoder.

The algorithms are evaluated on real-world datasets and synthetic datasets. The goal is to investigate their detection performance and scalability when working with large datasets.

The evaluation considers Average Precision, execution time and memory usage. Synthetic experiments also investigate the effects of dataset size, dimensionality and anomaly prevalence.

How to run the program


Install the dependencies:

pip install -r requirements.txt

Prepare the datasets:

python Hent\ data.py
python SyntheticDataGenerator.py

Run the experiments:

python compare_methods.py

Generate plots:

python plot_results.py
