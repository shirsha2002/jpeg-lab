# Supplementary checks for the course report

The main README describes the experiment. The submitted report uses the captured measurements in results. Table 7 adds a separate replay of all five fixed-quality sequences. This replay makes no classifier calls. It verifies the saved hashes, checks when an RGB state repeats and compares saves 20 and 21 byte for byte. Two suspected two-state cycles are checked again through save 22 by verify_counts.py.

Run these commands from JPEG-Lab with the provided Python environment. On a new computer first run Setup.cmd. Only the preparation command needs the source downloads. The supplied results already include the original predictions.

    .venv\Scripts\python.exe src\prepare.py
    .venv\Scripts\python.exe report\pixel_audit.py
    .venv\Scripts\python.exe report\verify_counts.py

The audit saves a separate pixel_replay.csv and checks it against pixel_audit.csv. A blank period means no repeated state appeared by save 21. Period 1 means a fixed point and period 2 means a two-state cycle. The first_recurrent_save column is the first occurrence of the state that later repeated. The final field is 1 if saves 20 and 21 are identical.

The word-processing file contains editable tables and Office Math. The PDF has the same body text, tables and measurements, with equations typeset separately. The project archive excludes all full datasets, weights and Python installations.
