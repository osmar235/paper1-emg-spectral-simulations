# Force files

Each Gxxx.csv.gz contains a single comma-separated time series sampled at 100 Hz. Values are drawn from source columns 1, 4 and 5. Headers and other source fields were removed.

| Column | Unit | Meaning |
|---|---|---|
| time_elapsed_native | s | Time since first numeric sample, in 0.01 s steps |
| force_N | N | Summed bilateral force as recorded, including baseline fluctuations |
| target_N | N | Fixed force target for this recording |

Read with Python using pandas.read_csv("experimental/force/G001.csv.gz"). Each file starts at zero on its own time axis.

## EMG files

Each file under emg/ is a gzip-compressed CSV. A file with the same code in force/ corresponds to the same participant. Time origins are specific to each device. No mechanical event time can be transferred to EMG without additional alignment evidence.

| Column | Description |
|---|---|
| time_s | Elapsed seconds from the first EMG sample, 1000 Hz |
| BR_R | Right brachioradialis |
| FCU_R | Right flexor carpi ulnaris |
| BR_L | Left brachioradialis |
| FCU_L | Left flexor carpi ulnaris |

Amplitudes retain the numeric scale of the acquisition export. No calibration to a physical unit is assumed. These are whole recordings before analysis filtering, rectification or window selection. The paper excluded FCU_L from pooled spectral outcomes due to low signal-to-noise ratio. Read with pandas.read_csv("experimental/emg/G001.csv.gz") using an available code.
