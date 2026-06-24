## SPINners-IASNLP2026_Project
This project is a rigorous experiment on the performance of Different Speech Enhancement Models.
We analyse CMGAN, MP-SENet, and Fast-FullSubNet for speech enhancement on the VoiceBank-DEMAND dataset. For analysis, we also used Whisper.

We conducted 3 sets of experiments:
* 3 Speech Enhancement Models on 3 conditions (clean, noisy, enhanced). The analysis was done on Pre-trained Whisper.
* The same analysis was done on Whisper fine-tuned on, pre-trained and fine-tuned SE models.
* All sets of the above experiments were repeated for SNR ratios of [1, 3, 5, 8, 13, 18, 21].

File descriptions are given below, and the IPython notebook is intuitive. Feel free to reach out to us for further clarification, if any.
#
#### File Description:

* IASNLP_Project_SPINners.ipynb is the main code engine.
* testset_txt.zip and trainset_txt.zip are the ground truth for ASR obtained from the VoiceBank Dataset here: https://datashare.ed.ac.uk/items/6ed35425-bf14-4d2b-93a1-0a4984952757
* The results folder contains the image results of all experiments obtained in the notebook.
* full_log.txt is the combined console output of all the experiments in the notebook.
* The results_analysis folder is obtained after parsing full_log.txt through se_results.py
* all_results.pkl contain the results in the all_results variable in the notebook (1st set of experiment with WHISPER Frozen).
* all_results_whisper_trained.pkl contain the results in whisper_ft_results variable in the notebook (2nd set of experiment with WHISPER Trainable).
#
### Authors:
* Lammibert Sumer^ (s.lammibert@iitg.ac.in)
* Prakhar Kumar Sonkar^ (p.sonkar@iitg.ac.in)
* Timothy Alex John^ (j.timothy@iitg.ac.in)

^ all authors have equal contributions.