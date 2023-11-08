#!/bin/bash

for i in {0..46}
do
  eval "python3 /home/pgoldschmid/src/tcn-updrafts-estimator/pred_analysis.py --time $i --save_path /home/pgoldschmid/Pictures/nn_pred_analysis_base"
done