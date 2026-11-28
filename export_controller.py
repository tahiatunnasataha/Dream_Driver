import json
import numpy as np

w = np.load("data/controller.npy")
with open("web/controller.json", "w") as f:
    json.dump({"w": [round(float(x), 6) for x in w]}, f)
print("saved web/controller.json with", len(w), "numbers")