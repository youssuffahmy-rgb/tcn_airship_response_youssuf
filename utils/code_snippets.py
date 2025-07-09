def extract_keys(data):
    keys = []
    if isinstance(data, dict):
        for key, value in data.items():
            keys.append(key)
    elif isinstance(data, list):
        for index, item in enumerate(data):
            keys.append(keys)
    else:
        raise RuntimeError("Data type used in yamle file not specified in the extract keys function.")
    return keys

def has_key(data,key):
    flag = False
    if isinstance(data, dict):
        if key in data.keys():
            flag = True
        # print("check key:", key, "data.keys()",data.keys(), "resulting flag", flag)

    else:
        raise RuntimeError("Cannot find dict type structure. Cannot check if key is in input file.")
    return flag

def get_feature_idx(data,feature_key):
    idx = None
    idx_count = 0
    if isinstance(data, dict):
        for key in extract_keys(data):
            if key == feature_key:
                idx = idx_count
                break
            else:
                idx_count += 1
    else:
        raise RuntimeError("Cannot find dict type structure. Cannot check if key is in input file.")
    if idx is None: raise KeyError("key not found in features")
    return idx

def print_progress_bar (iteration, total, prefix = '', suffix = '', decimals = 1, length = 100, fill = '█', printEnd = "\r"):
    """
    Call in a loop to create terminal progress bar
    @params:
        iteration   - Required  : current iteration (Int)
        total       - Required  : total iterations (Int)
        prefix      - Optional  : prefix string (Str)
        suffix      - Optional  : suffix string (Str)
        decimals    - Optional  : positive number of decimals in percent complete (Int)
        length      - Optional  : character length of bar (Int)
        fill        - Optional  : bar fill character (Str)
        printEnd    - Optional  : end character (e.g. "\r", "\r\n") (Str)
        
        Based on https://stackoverflow.com/questions/3173320/text-progress-bar-in-terminal-with-block-characters
    """
    percent = ("{0:." + str(decimals) + "f}").format(100 * (iteration / float(total)))
    filledLength = int(length * iteration // total)
    bar = fill * filledLength + '-' * (length - filledLength)
    print(f'\r{prefix} |{bar}| {percent}% {suffix}', end = printEnd)
    # Print New Line on Complete
    if iteration == total-1: 
        print()