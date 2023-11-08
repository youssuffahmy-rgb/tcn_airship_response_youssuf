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