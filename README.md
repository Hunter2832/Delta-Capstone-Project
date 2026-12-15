# Delta Air Lines Pension Fund Capstone

Georgia Tech Quantitative and Computational Finance capstone by Daniel Alexander, Garrett Brady, Hunter Gotwalt, and Christian Limon.

This project evaluates mean-CVaR asset allocation for the Delta Air Lines pension fund. It compares allocations that limit average losses in the worst periods with a Markowitz minimum-variance benchmark.

## Dashboard

Open [delta-force-cvar-model.html](dashboard/delta-force-cvar-model.html) in a web browser. If you are viewing the repository on GitHub, download the HTML file first, then open the local copy.

## Python analysis

The `math/` folder contains the optimization and analysis scripts, model assumptions, data preparation scripts, and exploratory notebooks.

From the repository root, install the script dependencies in your Python environment:

```sh
python3 -m pip install numpy pandas matplotlib cvxpy
```

The Python workflow requires historical input data supplied separately. Place the input CSVs in `math/data/raw/` and check the filenames, column names, and value types in `math/data_collection.py`. Then run:

```sh
python3 math/data_collection.py
python3 math/data_processing.py
python3 math/optimization.py
python3 math/analysis.py
```

The last two scripts write results to `math/outputs/`, including portfolio weights, the benchmark comparison, and sensitivity results.
