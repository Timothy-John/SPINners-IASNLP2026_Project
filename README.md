## SPINners-IASNLP2026_Project
This project is a rigorous experiment on the performance of Different Speech Enhancement Models.
We analyse CMGAN, MP-SENet, and Fast-FullSubNet for speech enhancement on the VoiceBank-DEMAND dataset. For analysis, we also used Whisper.

We conducted 2 x 3 sets of experiments. The following experiments were repeated on a full (large) and a small dataset:

* 3 Speech Enhancement Models on 3 conditions (clean, noisy, enhanced). The analysis was done on Pre-trained Whisper.
* The same analysis was done on Whisper fine-tuned on: pre-trained and fine-tuned SE models.
* All sets of the above experiments were repeated for SNR ratios of [1, 3, 5, 8, 13, 18, 21]. (This set of experiments was conducted only on a small dataset.

File descriptions are given below, and the IPython notebook is intuitive. Feel free to reach out to us for further clarification, if any.
#
#### File Description:

* **IASNLP_Project_SPINners.ipynb** is the main code engine.
* **testset_txt.zip** and **trainset_txt.zip** are the ground truth for ASR obtained from the VoiceBank Dataset here: https://datashare.ed.ac.uk/items/6ed35425-bf14-4d2b-93a1-0a4984952757
* The **results_small_test** and **results_large_test** folders contain the image results of all small and large experiments obtained in the notebook.
* **full_log_small_test.txt** and **full_log_large_test.txt** are the combined console output of all the small and large experiments in the notebook.
* The **results_analysis_small_test** and **results_analysis_large_test** folders are generated after parsing **full_log_small_test.txt** and **full_log_large_test.txt** using **se_results_small_test.py** and **se_results_large_test.py**, respectively.
* **all_results_small_test.pkl** and **all_results_large_test.pkl** contains the results from the all_results variable in the notebook for both the small and large tests (1st set of experiments with WHISPER Frozen).
* **all_results_whisper_trained_small_test.pkl** contains the results for the **whisper_ft_results** variable in the notebook for the small test (2nd experiment with WHISPER Trainable).
#
### Authors:
* Lammibert Sumer^ (s.lammibert@iitg.ac.in)
* Prakhar Kumar Sonkar^ (p.sonkar@iitg.ac.in)
* Timothy Alex John^ (j.timothy@iitg.ac.in)

^ all authors have equal contributions.
