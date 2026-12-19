# Force files

Each Gxxx.csv.gz contains a single comma-separated time series sampled at 100 Hz. Values are drawn from source columns 1, 4 and 5. Headers and other source fields were removed.

| Column | Unit | Meaning |
|---|---|---|
| time_elapsed_native | s | Time since first numeric sample, in 0.01 s steps |
| force_N | N | Summed bilateral force as recorded, including baseline fluctuations |
| target_N | N | Fixed force target for this recording |

Read with Python using pandas.read_csv("experimental/force/G001.csv.gz"). Each file starts at zero on its own time axis.
