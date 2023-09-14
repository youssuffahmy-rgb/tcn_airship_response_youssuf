from particle_filter.particle_filter import ParticleFilter
import tqdm
import os
import json
from multiprocessing import Pool
import pandas as pd
import time

# Settings:
DATA_DIR = "dataset/v3/test_pf_2/x"
OUTPUT_DIR = "debug"
N_PROCESSES = 1


def run_particle_filter(filepath):
    # Prepare data
    x = pd.read_csv(filepath)
    x = x.drop(columns=["t"])
    x = x.to_numpy()

    # Prepare particle filter
    particle_filter = ParticleFilter()

    # Run particle filter
    for x_i in x:
        pos = x_i[0:2]
        w = x_i[2]

        start_time = time.perf_counter()
        estimate, _ = particle_filter.run_filter_step(pos, w)
        end_time = time.perf_counter()
        print(end_time - start_time)

    # Save estimate
    output_filepath = os.path.join(OUTPUT_DIR, filepath.split("/")[-1].replace("csv", "json"))
    estimate = estimate.tolist()
    with open(output_filepath, "w") as f:
        json.dump(estimate, f)


def main():
    file_paths = [os.path.join(DATA_DIR, filename) for filename in os.listdir(DATA_DIR)]

    # Run particle filter using parallel computing
    print("Started. Progress:")
    with Pool(N_PROCESSES) as pool:
        for _ in tqdm.tqdm(pool.imap(run_particle_filter, file_paths),
                      total=len(file_paths), smoothing=0.001):
            pass
    print("Completed.")


if __name__ == '__main__':
    main()
