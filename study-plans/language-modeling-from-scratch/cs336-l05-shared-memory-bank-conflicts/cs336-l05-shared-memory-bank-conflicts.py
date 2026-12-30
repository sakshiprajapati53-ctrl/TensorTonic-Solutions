import numpy as np

def bank_conflict_analysis(byte_addresses: np.ndarray, num_banks: int = 32, bank_width_bytes: int = 4) -> dict:
    """
    Returns a dict of int64 arrays: bank_ids and conflict_degree.
    """
    byte_addresses = np.asarray(byte_addresses,dtype = int)
    b_id = (byte_addresses// bank_width_bytes) % num_banks
    conflict_degree = np.empty(byte_addresses.shape, dtype=int)
    for b in np.unique(b_id):
        lane_mask = b_id == b
        conflict_degree[lane_mask] = np.unique(byte_addresses[lane_mask]).size
    return {"bank_ids":b_id,"conflict_degree":conflict_degree}