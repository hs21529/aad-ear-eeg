#Purpose of this file: 
# 1. Find dataset
# 2. Discover what files exist
# 3. Open one participant file and inspect contents
# 4. Map EEG columns to in-ear, around-ear, and scalp-EEG
# 5. Verify experimental structure (e.g., duration of trials) is preserved in dataset

from pathlib import Path #turns file/folder paths into interactive objects with built-in actions instead of just messy text strings
from scipy.io import whosmat, loadmat #allows you to work with MATLAB .mat data files
#loadmat reads a .mat file and loads its contents into Python by turning MATLAB arrays into NumPy arrays
#whosmat peeks at names, sizes, and data types without loading all the recordings into memory

#Find root folder of this project
project_root = Path(__file__).resolve().parents[1] #Use path instead of writing raw folder location to ensure code works on different computers

#Build path to preprocessed Ear-SAAD dataset
data_dir = project_root / "data" / "published_preprocessed"

print("Project root: ")
print(project_root)

print("\nData directory: ")
print(data_dir)

#Confirm published processed dataset actually exists as a project folder
print("\nData directory exists: ")
print(data_dir.exists()) #Need to check whether a file/folder actually is at this path - Python can construct paths that do not actually exist

#Print preprocessed Ear-SAAD dataset
print("\nTop level contents: ")

for item in sorted(data_dir.iterdir()): #For each item (data_dir.iterdir() means give me each item directly inside this folder) in published_preprocessed folder:
    if item.is_dir(): #Ask if this item is a directory/folder. If not, label as file
        kind = "folder"
    else:
        kind = "file"
    print(f"{kind:6} {item.name}")

#Make an empty counting box: each file ending gets its own count
extensions = {}

#Look inside this folder AND all the folders inside it, like opening boxes inside boxes
for path in data_dir.rglob("*"):
    #Count files only; skip folders
    if path.is_file():
        extension = path.suffix.lower() #stores file extension, e.g.: ".mat" in something.mat

        #If we have never seen this file ending before, start its count at zero
        if extension not in extensions:
            extensions[extension] = 0

        #We found one more file with this ending, so add one to its count
        extensions[extension] += 1

print("\nFile types found: ")

#Show each file ending and its count, in alphabetical order
for extension, count in sorted(extensions.items()):
    print(f"{extension or '[no extension]'} : {count}")

#Make an alphabetized list of all MATLAB files; * means any name can go here
mat_files = sorted(data_dir.rglob("*.mat"))

print(f"\nNumber of .mat files: {len(mat_files)}")

#Show only the first 10 files so the screen does not get too crowded
for path in mat_files[:10]:
    #Show the directions starting at our data folder, instead of the whole computer path
    print(path.relative_to(data_dir))

#Join folder names like stepping stones to find participant 1's file
subject1_file = data_dir / "preprocessedData" / "dataSubject1.mat"

print("\nSubject 1 file: ")
print(subject1_file)

print("dataSubject1.mat actually exists: ")
print(subject1_file.exists())

#Peek at the labels and sizes of the things in the file before opening all its data
variables = whosmat(subject1_file)

print("\nVariables inside dataSubject1.mat:")

#For each thing, show its name, its size (shape), and what kind of data it holds
for name, shape, data_type in variables:
    print(f"{name:25} shape={shape!s:20} type={data_type}")

#Open participant 1's file and put its contents in a box we can look things up in by name
subject_data = loadmat(
    subject1_file,
    #Remove extra size-one wrappers, like taking a toy out of an extra box
    squeeze_me = True,
    #Let MATLAB groups act like objects whose named parts Python can read
    struct_as_record=False
)

#Sampling rate means how many measurements were saved each second
print("\nSampling rate: ")
print(subject_data["fs"])

#A trial is one listening round; attended means the person was asked to pay attention to it
print("\nAttended speaker for each trial: ")
print(subject_data["attSpeaker"])

print("\nAttended ear for each trial: ")
print(subject_data["attendedEar"])

#Show the saved label for the video setup used in each listening round
print("\nVideo condition for each trial: ")
print(subject_data["videoCondition"])

#A channel is one stream of measurements; these labels tell us which stream is which
channels = subject_data["channels"]

print("\nNumber of channel labels: ")
print(len(channels))

print("\nChannel labels: ")
#Read each label with its position number; Python starts counting positions at zero
for i, channel in enumerate(channels):
    print(i, channel)

#EEG records tiny electrical signals from the brain; get the recordings for all rounds
eeg_trials = subject_data["eegTrials"]

print("\nNumber of EEG trials: ")
print(len(eeg_trials))

print("\nEEG trial shapes: ")

#Show each recording's table size and number type; rows are time points, columns are channels
for i, trial in enumerate(eeg_trials):
    print(f"Trial {i + 1}: shape = {trial.shape}, dtype = {trial.dtype}")

#A speech envelope follows how a voice gets louder and softer over time
envelopes = subject_data["envelopes"]

print("\nEnvelope trial shapes: ")

#Show the size and number type of each round's speech-envelope table
for i, envelope in enumerate(envelopes):
    print(f"Trial {i + 1}: shape = {envelope.shape}, dtype = {envelope.dtype}")

print("\nSmall sample from Trial 1 EEG: ")
#Open the first round (position 0) and show just its first 5 rows and first 5 columns
print(eeg_trials[0][:5, :5])

#These are the labels for sensors sitting inside the left and right ears
in_ear_names = [
    "ELA", "ELB", "ELC", "ELE", "ELI", "ELT", #Left
    "ERA", "ERB", "ERC", "ERE", "ERI", "ERT" #Right
]

#Save the column position of every channel whose label is on our in-ear list
in_ear_indices = [
    i for i, channel in enumerate(channels)
    if channel in in_ear_names
]

print("\nIn-ear channels: ")
for i in in_ear_indices:
    print(i, channels[i])

print("\nNumber of in-ear channels: ")
print(len(in_ear_indices))

#These are the labels for sensors placed around the ears
around_ear_names = [
    "cEL1", "cEL2", "cEL3", "cEL4", "cEL5", "cEL6", "cEL7", "cEL8", "cEL9", #Left
    "cER1", "cER2", "cER3", "cER4", "cER5", "cER6", "cER7", "cER8", "cER9", "cER10" #Right
]

#Save the column positions whose labels match our around-ear list
around_ear_indices = [
    i for i, channel in enumerate(channels)
    if channel in around_ear_names
]

print("\nAround-ear channels: ")
for i in around_ear_indices:
    print(i, channels[i])

print("\nNumber of around-ear channels: ")
print(len(around_ear_indices))

#These are the labels we use for the scalp group of sensors
scalp_names = [
    "O1", "Pz", "P3", "P7", "CP1", "CP5", "M1", "Cz",
    "C3", "T7", "FC1", "FC5", "F3", "F7", "Fp1",
    "O2", "P4", "P8", "CP2", "CP6", "M2", "C4", "T8",
    "FC2", "FC6", "Fz", "F4", "F8", "Fp2"
]

#Save the column positions whose labels match our scalp list
scalp_indices = [
    i for i, channel in enumerate(channels)
    if channel in scalp_names
]

print("\nScalp channels: ")
for i in scalp_indices:
    print(i, channels[i])

print("\nNumber of scalp channels: ")
print(len(scalp_indices))

#Find the position of this extra channel so we can count it in its own group
shared_index = list(channels).index("Fp1-cr")

print("\nShared channel: ")
print(channels[shared_index])



print("\nFinal checks: ")

#An assert is a checkpoint: stop with an error if the statement is false
#We expect six rounds of recordings and six labels in each trial-information list
assert len(eeg_trials) == 6
assert len(envelopes) == 6
assert len(subject_data["attSpeaker"]) == 6
assert len(subject_data["attendedEar"]) == 6
assert len(subject_data["videoCondition"]) == 6
print("Six-trial structure confirmed")

print()

#Check that every EEG column has one channel label
for i, eeg_trial in enumerate(eeg_trials):
    #shape[1] counts columns: each measurement column needs a channel name
    assert eeg_trial.shape[1] == len(channels)
print("Each trial has expected number of labeled channels")

print()

#Check channel counts
assert len(in_ear_indices) == 12
assert len(around_ear_indices) == 19
assert len(scalp_indices) == 29
print("Channel counts as expected")

print()

#Check that all 61 channels are counted once
#Put the position lists together into one big list
all_indices = (
    in_ear_indices
    + around_ear_indices
    + scalp_indices
    + [shared_index]
)

#There should be 61 entries in our big list
assert len(all_indices) == 61
#A set removes repeats; 61 different positions means we did not count any position twice
assert len(set(all_indices)) == 61
print("All channels categorized once")

print()

#Check that EEG and speech envelopes have matching numbers of time points
#Pair each brain recording with the speech envelopes from the same listening round
for i, (eeg, envelope) in enumerate (zip(eeg_trials, envelopes)):
    #shape[0] counts rows: both tables should have the same number of time points
    assert eeg.shape[0] == envelope.shape[0]
    #There should be two speech-envelope columns, one for each speaker
    assert envelope.shape[1] == 2
    print(f"Trial {i + 1}: EEG & envelope both contain {eeg.shape[0]} time samples")

#Keep the measurements-per-second number handy so we can work out how long each round lasted
fs = subject_data["fs"]

print()

#Check trial duration
for i, eeg_trial in enumerate(eeg_trials):
    #Number of measurements divided by measurements per second gives seconds
    duration_seconds = eeg_trial.shape[0] / fs
    #Each listening round should last 600 seconds, which is 10 minutes
    assert duration_seconds == 600
    print(f"Trial {i + 1}: {duration_seconds / 60:.1f} minutes")

print()

#If we reached here, none of our checkpoints found a problem
print("All checks passed")
#Purpose of this file: 
# 1. Find dataset
# 2. Discover what files exist
# 3. Open one participant file and inspect contents
# 4. Map EEG columns to in-ear, around-ear, and scalp-EEG
# 5. Verify experimental structure (e.g., duration of trials) is preserved in dataset

from pathlib import Path #turns file/folder paths into interactive objects with built-in actions instead of just messy text strings
from scipy.io import whosmat, loadmat #allows you to work with MATLAB .mat data files
#loadmat reads a .mat file and loads its contents into Python by turning MATLAB arrays into NumPy arrays
#whosmat peeks at names, sizes, and data types without loading all the recordings into memory

#Find root folder of this project
project_root = Path(__file__).resolve().parents[1] #Use path instead of writing raw folder location to ensure code works on different computers

#Build path to preprocessed Ear-SAAD dataset
data_dir = project_root / "data" / "published_preprocessed"

print("Project root: ")
print(project_root)

print("\nData directory: ")
print(data_dir)

#Confirm published processed dataset actually exists as a project folder
print("\nData directory exists: ")
print(data_dir.exists()) #Need to check whether a file/folder actually is at this path - Python can construct paths that do not actually exist

#Print preprocessed Ear-SAAD dataset
print("\nTop level contents: ")

for item in sorted(data_dir.iterdir()): #For each item (data_dir.iterdir() means give me each item directly inside this folder) in published_preprocessed folder:
    if item.is_dir(): #Ask if this item is a directory/folder. If not, label as file
        kind = "folder"
    else:
        kind = "file"
    print(f"{kind:6} {item.name}")

#Make an empty counting box: each file ending gets its own count
extensions = {}

#Look inside this folder AND all the folders inside it, like opening boxes inside boxes
for path in data_dir.rglob("*"):
    #Count files only; skip folders
    if path.is_file():
        extension = path.suffix.lower() #stores file extension, e.g.: ".mat" in something.mat

        #If we have never seen this file ending before, start its count at zero
        if extension not in extensions:
            extensions[extension] = 0

        #We found one more file with this ending, so add one to its count
        extensions[extension] += 1

print("\nFile types found: ")

#Show each file ending and its count, in alphabetical order
for extension, count in sorted(extensions.items()):
    print(f"{extension or '[no extension]'} : {count}")

#Make an alphabetized list of all MATLAB files; * means any name can go here
mat_files = sorted(data_dir.rglob("*.mat"))

print(f"\nNumber of .mat files: {len(mat_files)}")

#Show only the first 10 files so the screen does not get too crowded
for path in mat_files[:10]:
    #Show the directions starting at our data folder, instead of the whole computer path
    print(path.relative_to(data_dir))

#Join folder names like stepping stones to find participant 1's file
subject1_file = data_dir / "preprocessedData" / "dataSubject1.mat"

print("\nSubject 1 file: ")
print(subject1_file)

print("dataSubject1.mat actually exists: ")
print(subject1_file.exists())

#Peek at the labels and sizes of the things in the file before opening all its data
variables = whosmat(subject1_file)

print("\nVariables inside dataSubject1.mat:")

#For each thing, show its name, its size (shape), and what kind of data it holds
for name, shape, data_type in variables:
    print(f"{name:25} shape={shape!s:20} type={data_type}")

#Open participant 1's file and put its contents in a box we can look things up in by name
subject_data = loadmat(
    subject1_file,
    #Remove extra size-one wrappers, like taking a toy out of an extra box
    squeeze_me = True,
    #Let MATLAB groups act like objects whose named parts Python can read
    struct_as_record=False
)

#Sampling rate means how many measurements were saved each second
print("\nSampling rate: ")
print(subject_data["fs"])

#A trial is one listening round; attended means the person was asked to pay attention to it
print("\nAttended speaker for each trial: ")
print(subject_data["attSpeaker"])

print("\nAttended ear for each trial: ")
print(subject_data["attendedEar"])

#Show the saved label for the video setup used in each listening round
print("\nVideo condition for each trial: ")
print(subject_data["videoCondition"])

#A channel is one stream of measurements; these labels tell us which stream is which
channels = subject_data["channels"]

print("\nNumber of channel labels: ")
print(len(channels))

print("\nChannel labels: ")
#Read each label with its position number; Python starts counting positions at zero
for i, channel in enumerate(channels):
    print(i, channel)

#EEG records tiny electrical signals from the brain; get the recordings for all rounds
eeg_trials = subject_data["eegTrials"]

print("\nNumber of EEG trials: ")
print(len(eeg_trials))

print("\nEEG trial shapes: ")

#Show each recording's table size and number type; rows are time points, columns are channels
for i, trial in enumerate(eeg_trials):
    print(f"Trial {i + 1}: shape = {trial.shape}, dtype = {trial.dtype}")

#A speech envelope follows how a voice gets louder and softer over time
envelopes = subject_data["envelopes"]

print("\nEnvelope trial shapes: ")

#Show the size and number type of each round's speech-envelope table
for i, envelope in enumerate(envelopes):
    print(f"Trial {i + 1}: shape = {envelope.shape}, dtype = {envelope.dtype}")

print("\nSmall sample from Trial 1 EEG: ")
#Open the first round (position 0) and show just its first 5 rows and first 5 columns
print(eeg_trials[0][:5, :5])

#These are the labels for sensors sitting inside the left and right ears
in_ear_names = [
    "ELA", "ELB", "ELC", "ELE", "ELI", "ELT", #Left
    "ERA", "ERB", "ERC", "ERE", "ERI", "ERT" #Right
]

#Save the column position of every channel whose label is on our in-ear list
in_ear_indices = [
    i for i, channel in enumerate(channels)
    if channel in in_ear_names
]

print("\nIn-ear channels: ")
for i in in_ear_indices:
    print(i, channels[i])

print("\nNumber of in-ear channels: ")
print(len(in_ear_indices))

#These are the labels for sensors placed around the ears
around_ear_names = [
    "cEL1", "cEL2", "cEL3", "cEL4", "cEL5", "cEL6", "cEL7", "cEL8", "cEL9", #Left
    "cER1", "cER2", "cER3", "cER4", "cER5", "cER6", "cER7", "cER8", "cER9", "cER10" #Right
]

#Save the column positions whose labels match our around-ear list
around_ear_indices = [
    i for i, channel in enumerate(channels)
    if channel in around_ear_names
]

print("\nAround-ear channels: ")
for i in around_ear_indices:
    print(i, channels[i])

print("\nNumber of around-ear channels: ")
print(len(around_ear_indices))

#These are the labels we use for the scalp group of sensors
scalp_names = [
    "O1", "Pz", "P3", "P7", "CP1", "CP5", "M1", "Cz",
    "C3", "T7", "FC1", "FC5", "F3", "F7", "Fp1",
    "O2", "P4", "P8", "CP2", "CP6", "M2", "C4", "T8",
    "FC2", "FC6", "Fz", "F4", "F8", "Fp2"
]

#Save the column positions whose labels match our scalp list
scalp_indices = [
    i for i, channel in enumerate(channels)
    if channel in scalp_names
]

print("\nScalp channels: ")
for i in scalp_indices:
    print(i, channels[i])

print("\nNumber of scalp channels: ")
print(len(scalp_indices))

#Find the position of this extra channel so we can count it in its own group
shared_index = list(channels).index("Fp1-cr")

print("\nShared channel: ")
print(channels[shared_index])



print("\nFinal checks: ")

#An assert is a checkpoint: stop with an error if the statement is false
#We expect six rounds of recordings and six labels in each trial-information list
assert len(eeg_trials) == 6
assert len(envelopes) == 6
assert len(subject_data["attSpeaker"]) == 6
assert len(subject_data["attendedEar"]) == 6
assert len(subject_data["videoCondition"]) == 6
print("Six-trial structure confirmed")

print()

#Check that every EEG column has one channel label
for i, eeg_trial in enumerate(eeg_trials):
    #shape[1] counts columns: each measurement column needs a channel name
    assert eeg_trial.shape[1] == len(channels)
print("Each trial has expected number of labeled channels")

print()

#Check channel counts
assert len(in_ear_indices) == 12
assert len(around_ear_indices) == 19
assert len(scalp_indices) == 29
print("Channel counts as expected")

print()

#Check that all 61 channels are counted once
#Put the position lists together into one big list
all_indices = (
    in_ear_indices
    + around_ear_indices
    + scalp_indices
    + [shared_index]
)

#There should be 61 entries in our big list
assert len(all_indices) == 61
#A set removes repeats; 61 different positions means we did not count any position twice
assert len(set(all_indices)) == 61
print("All channels categorized once")

print()

#Check that EEG and speech envelopes have matching numbers of time points
#Pair each brain recording with the speech envelopes from the same listening round
for i, (eeg, envelope) in enumerate (zip(eeg_trials, envelopes)):
    #shape[0] counts rows: both tables should have the same number of time points
    assert eeg.shape[0] == envelope.shape[0]
    #There should be two speech-envelope columns, one for each speaker
    assert envelope.shape[1] == 2
    print(f"Trial {i + 1}: EEG & envelope both contain {eeg.shape[0]} time samples")

#Keep the measurements-per-second number handy so we can work out how long each round lasted
fs = subject_data["fs"]

print()

#Check trial duration
for i, eeg_trial in enumerate(eeg_trials):
    #Number of measurements divided by measurements per second gives seconds
    duration_seconds = eeg_trial.shape[0] / fs
    #Each listening round should last 600 seconds, which is 10 minutes
    assert duration_seconds == 600
    print(f"Trial {i + 1}: {duration_seconds / 60:.1f} minutes")

print()

#If we reached here, none of our checkpoints found a problem
print("All checks passed")
