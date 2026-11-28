# data

Trained models and results.

- vae.pt: ConvVAE (the eyes)
- mdnrnn.pt: MDN-RNN (the imagination)
- controller.npy: the ghost driver (289 numbers)
- latents.npz: every training frame encoded to 32 numbers
- tau_experiment.png, vae_check.png, views.png, episode_*.gif: results

rollouts.npz (the raw driving data) is not included because it is too large.
Recreate it with: python collect.py
