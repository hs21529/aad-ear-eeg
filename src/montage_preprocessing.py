#Applies montage-specific preprocessing to Ear-SAAD EEG before auditory attention decoding
#CAR and Frobenius normalization computed using only the electrodes belonging to the candidate montage

import numpy as np

def apply_common_average_reference(eeg):
    #EEG shape should be time samples x selected channels
    assert eeg.ndim == 2

    #Count how many non-NaN electrodes are available at every time point
    valid_channel_count = np.sum(~np.isnan(eeg), axis = 1, keepdims=True)

    #Sum available channels while ignoring NaNs
    channel_sum = np.nansum(eeg, axis=1, keepdims=True)

    #Calculate common average using only available electrodes in this candidate montage
    samplewise_mean = np.divide(channel_sum, valid_channel_count, out=np.full(channel_sum.shape, np.nan, dtype=float), where=valid_channel_count > 0)

    #Subtract candidate-montage average
    car_eeg = eeg - samplewise_mean

    return car_eeg

def apply_frobenius_normalization(eeg):
    assert eeg.ndim == 2

    #Calculate the frobenius norm across all valid (non-NaN) time x channel values in the trial
    frobenius_norm = np.sqrt(np.nansum(eeg ** 2))

    #If CAR leaves no usable differential signal, avoid dividing by zero
    if frobenius_norm == 0:
        return eeg.copy()

    normalized_eeg = (eeg / frobenius_norm)

    return normalized_eeg


def preprocess_montage(eeg):
    #Apply candidate-specific common average reference
    car_eeg = apply_common_average_reference(eeg)

    #Normalize entire candidate trial to candidate-specific post-CAR Frobenius norm
    normalized_eeg = apply_frobenius_normalization(car_eeg)

    #Ear-SAAD marks rejected samples as NaN --> after CAR and normalization, convert them to zero so the decoder can accept the matrix
    preprocessed_eeg = np.nan_to_num(normalized_eeg, nan=0.0)

    return preprocessed_eeg

if __name__ == "__main__":
    test_eeg = np.array(
        [
            [4.0, 8.0, np.nan, 12.0],
            [2.0, 6.0, 10.0, 14.0],
            [5.0, np.nan, np.nan, np.nan]
        ]
    )

    car_eeg = apply_common_average_reference(
        test_eeg
    )

    print("Original EEG:")
    print(test_eeg)

    print("\nCAR EEG:")
    print(car_eeg)

    print(
        "\nMean after CAR:",
        np.nanmean(
            car_eeg,
            axis=1
        )
    )

    car_eeg = apply_common_average_reference(
        test_eeg
    )

    normalized_eeg = apply_frobenius_normalization(
        car_eeg
    )

    print()

    print("Frobenius-normalized EEG:")
    print(normalized_eeg)

    normalized_frobenius_norm = np.sqrt(np.nansum(normalized_eeg ** 2))

    assert np.isclose(normalized_frobenius_norm, 1.0)

    print("Frobenius norm after normalization:", normalized_frobenius_norm)

    preprocessed_eeg = preprocess_montage(test_eeg)

    print()

    print("Final preprocessed EEG:")
    print(preprocessed_eeg)

    print("\nContains NaN after final preprocessing:", np.isnan(preprocessed_eeg).any())

    print("Final Frobenius norm:", np.sqrt(np.sum(preprocessed_eeg ** 2)))