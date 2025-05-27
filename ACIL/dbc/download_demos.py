import sys
import os

import gdown


DIR = "./expert_datasets"

# TODO: Update url
DEMOS = {
    "ant": [("10000", "1_w5gqghmgyQrzzc9jWZ1vNhDHPp5xixH")],
    "hand": [("10000_v2", "1pmKvU02ZNMRgLVZ2EdEdHAnsRHUteUZq")],
    "maze2d": [("100", "1dRbai0L7F4qUri8M450qNlTBAPWsHy4n")],
    "pick": [("10000_clip", "1eghVBwG0m9PVSYTo2JFxEQYfi8lT9-dz")],
    "walker": [("5traj_processed", "192hkxoeQT2P_uiUhee-xuwLAt4QV92Xo")],
    "halfcheetah": [("5traj_processed", "1TSU3GOhZKgr90U-lndGnsaJPRAADkHUG")],
}


if __name__ == "__main__":
    tasks = []
    if len(sys.argv) > 1:
        tasks = sys.argv[1:]
    else:
        tasks = DEMOS.keys()

    os.makedirs(DIR, exist_ok=True)

    for task in tasks:
        for postfix, id in DEMOS[task]:
            url = "https://drive.google.com/uc?id=" + id
            target_path = "%s/%s_%s.pt" % (DIR, task, postfix)
            if os.path.exists(target_path):
                print("%s is already downloaded." % target_path)
            else:
                print("Downloading demo (%s_%s) from %s" % (task, postfix, url))
                gdown.download(url, target_path)
