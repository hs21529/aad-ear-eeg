#Shared correlation-based AAD evaluation for linear and nonlinear decoders
import numpy as np

def evaluate_reconstruction(reconstructed_envelope, speech_envelopes, attended_column, fs, decision_window_seconds, legacy_behavior = False):
    #Convert inputs to NumPy arrays
    reconstructed_envelope = np.asarray(reconstructed_envelope)
    speech_envelopes = np.asarray(speech_envelopes)

    #Validate input dimensions
    assert reconstructed_envelope.ndim == 1
    assert speech_envelopes.shape == (len(reconstructed_envelope), 2)
    assert attended_column in (0, 1)
    assert fs > 0
    assert decision_window_seconds > 0 

    #Convert window duration to samples
    samples_per_window = int(decision_window_seconds * fs)

    assert samples_per_window >= 2

    #Count complete nonoverlapping windows
    n_decision_windows = (len(reconstructed_envelope) // samples_per_window)

    assert n_decision_windows > 0 

    #Store information about every decision
    correct_predictions = []
    predicted_speakers = []

    attended_correlations = []
    unattended_correlations = []
    correlation_margins = []

    valid_predictions = []
    window_start_samples = []

    #Evaluate each deicision window
    for window_index in range(n_decision_windows):
        window_start = (window_index * samples_per_window)
        window_end = (window_start + samples_per_window)

        #Extract the three corresponding signals
        reconstructed_window = (reconstructed_envelope[window_start:window_end])
        speaker_1_window = (speech_envelopes[window_start:window_end, 0])
        speaker_2_window = (speech_envelopes[window_start:window_end, 1])

        #Handle constant reconstructions
        reconstruction_constant = np.all(reconstructed_window == reconstructed_window[0])

        if reconstruction_constant: 
            speaker_1_correlation = np.nan
            speaker_2_correlation = np.nan
        else: 
            #Correlation can be undefined if a signal has zero variance
            with np.errstate(invalid = "ignore", divide = "ignore"):
                speaker_1_correlation = np.corrcoef(reconstructed_window, speaker_1_window)[0,1]
                speaker_2_correlation = np.corrcoef(reconstructed_window, speaker_2_window)[0, 1]

        #Identify attended and unattended correlations
        if attended_column == 0:
            attended_correlation = (speaker_1_correlation)
            unattended_correlation = (speaker_2_correlation)
        else:
            attended_correlation = (speaker_2_correlation)
            unattended_correlation = (speaker_1_correlation)

        #Determine whether the classification is valid
        correlations_valid = (np.isfinite(speaker_1_correlation) and np.isfinite(speaker_2_correlation))

        correlation_tie = (correlations_valid and speaker_1_correlation == speaker_2_correlation)

        prediction_valid = (correlations_valid and not correlation_tie)

        #Classify auditory attention
        if reconstruction_constant:
            predicted_speaker = -1
        elif legacy_behavior:
            #Reproduce original classification behavior
            if speaker_1_correlation > speaker_2_correlation:
                predicted_speaker = 0
            else:
                predicted_speaker = 1
        elif legacy_behavior:
            #Reproduce original classification behavior
            if speaker_1_correlation > speaker_2_correlation:
                predicted_speaker = 0
            else:
                predicted_speaker = 1
        elif not prediction_valid:
            #-1 indicates an undecided classification
            predicted_speaker = -1
        elif speaker_1_correlation > speaker_2_correlation:
            predicted_speaker = 0
        else:
            predicted_speaker = 1

        #Calculate decision correctness
        prediction_correct = (predicted_speaker == attended_column)

        #Calculate signed correlation margin
        correlation_margin = (attended_correlation - unattended_correlation)

        #Store this window's results
        correct_predictions.append(prediction_correct)
        predicted_speakers.append(predicted_speaker)
        attended_correlations.append(attended_correlation)
        unattended_correlations.append(unattended_correlation)
        correlation_margins.append(correlation_margin)
        valid_predictions.append(prediction_valid)
        window_start_samples.append(window_start)

    #Calculate accuracy across all windows
    accuracy = float(np.mean(correct_predictions))

    #Return all evaluation information
    return {
        "accuracy": accuracy,
        "correct_predictions": correct_predictions,
        "predicted_speakers": predicted_speakers,
        "attended_correlations": attended_correlations,
        "unattended_correlations": unattended_correlations,
        "correlation_margins": correlation_margins,
        "valid_predictions": valid_predictions,
        "window_start_samples": window_start_samples,
        "n_decisions": n_decision_windows
    }

#Evaluate one reconstruction at multiple decision-window durations
def evaluate_multiple_windows(reconstructed_envelope, speech_envelopes, attended_column, fs, windows_seconds, legacy_behavior = False):
    results_by_window = {}

    for decision_window_seconds in windows_seconds:
        results_by_window[decision_window_seconds] = evaluate_reconstruction(reconstructed_envelope, speech_envelopes, attended_column, fs, decision_window_seconds, legacy_behavior = legacy_behavior)

    return results_by_window