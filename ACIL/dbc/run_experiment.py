import subprocess
for j in ["5","2"]:
    process = subprocess.Popen(["bash", "runs/reacher/bc_"+j+".sh"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    # 等待程式執行完成
    stdout, stderr = process.communicate()

    # 印出執行結果
    print(stdout.decode("utf-8"))
    print(stderr.decode("utf-8"))
    # mpc_r = 0
    # print(f"MPC round: {mpc_r}")