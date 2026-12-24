def load_data(input_filename):
    """
    Reads the aircraft landing scheduling problem instance(s) from a file.

    The file may contain one or more cases. Each case has the following format:
        Line 1: <num_planes> <freeze_time>
        For each plane (i = 1, …, num_planes):
            - A line with 6 numbers:
                  appearance_time earliest_landing_time target_landing_time
                  latest_landing_time penalty_cost_early penalty_cost_late
            - One or more subsequent lines containing exactly num_planes separation times.
              (Separation times for plane i with respect to planes 1..num_planes. They may span multiple lines.)

    Returns:
        A list of dictionaries, where each dictionary contains the keys:
            - "num_planes"  : int
            - "freeze_time" : float
            - "planes"      : list of dicts (one per plane)
            - "separation"  : list of lists of floats
    """
    cases = []
    try:
        with open(input_filename, "r") as f:
            # Read all non-empty lines.
            all_lines = [line.strip() for line in f if line.strip()]
    except Exception as e:
        raise RuntimeError(f"Error reading input file '{input_filename}': {e}")

    idx = 0
    total_lines = len(all_lines)
    while idx < total_lines:
        # Parse the first line of a case: num_planes and freeze_time.
        try:
            tokens = all_lines[idx].split()
            num_planes = int(tokens[0])
            freeze_time = float(tokens[1])
        except Exception as e:
            raise ValueError(f"Error parsing case header at line {idx + 1}: {e}")
        idx += 1

        planes = []
        separation = []

        for plane_index in range(num_planes):
            if idx >= total_lines:
                raise ValueError(f"Insufficient lines for plane {plane_index + 1} parameters.")
            params_tokens = all_lines[idx].split()
            idx += 1
            if len(params_tokens) < 6:
                raise ValueError(f"Plane {plane_index + 1}: Expected 6 parameters, got {len(params_tokens)}.")
            try:
                appearance = float(params_tokens[0])
                earliest = float(params_tokens[1])
                target = float(params_tokens[2])
                latest = float(params_tokens[3])
                penalty_early = float(params_tokens[4])
                penalty_late = float(params_tokens[5])
            except Exception as e:
                raise ValueError(f"Plane {plane_index + 1}: Error converting parameters: {e}")

            planes.append({
                "appearance": appearance,
                "earliest": earliest,
                "target": target,
                "latest": latest,
                "penalty_early": penalty_early,
                "penalty_late": penalty_late
            })

            # Read exactly num_planes separation times (may span multiple lines)
            sep_tokens = []
            while len(sep_tokens) < num_planes:
                if idx >= total_lines:
                    raise ValueError(f"Not enough lines to read separation times for plane {plane_index + 1}.")
                sep_tokens.extend(all_lines[idx].split())
                idx += 1
            # In case more tokens were read than needed:
            sep_tokens = sep_tokens[:num_planes]
            try:
                sep_times = [float(token) for token in sep_tokens]
            except Exception as e:
                raise ValueError(f"Plane {plane_index + 1}: Error converting separation times: {e}")
            separation.append(sep_times)

        # Append the parsed case as a dictionary.
        runway = [[1, 2, 3],
                  [1, 2, 3],
                  [1, 2, 3],
                  [1, 2, 3, 4],
                  [1, 2, 3, 4],
                  [1, 2, 3],
                  [1, 2],
                  [1, 2, 3],
                  [1, 2, 3, 4],
                  [1, 2, 3, 4, 5],
                  [1, 2, 3, 4, 5],
                  [1, 2, 3, 4, 5],
                  [1, 2, 3, 4, 5],
                  ]
        case_id = int(input_filename.replace('.txt', '').split('airland')[-1]) - 1
        for num_runways in runway[case_id]:
            case_data = {
                "num_planes": num_planes,
                "num_runways": num_runways,
                "freeze_time": freeze_time,
                "planes": planes,
                "separation": separation,
            }
            cases.append(case_data)
    return cases
