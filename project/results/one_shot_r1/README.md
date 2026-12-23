# 医疗资格预筛实验复核

[课程报告](../../report.md) · [小组项目仓库](https://github.com/MereStarter/PatientFilterAgent/tree/6f560570ddaec4e03449c7d07fff79fdd8c1d8e0) · [完整实验复核说明](https://github.com/MereStarter/PatientFilterAgent/tree/6f560570ddaec4e03449c7d07fff79fdd8c1d8e0/results/one_shot_r1/README.md)

## 从逐例裁决复核报告

在个人课程仓库的 `project/` 目录下用 Python 3.12 执行以下命令。两个脚本仅依赖标准库，运行时会重新生成对应图表或统计文件。

```shell
python scripts/report_figures.py
python scripts/report_significance.py
```

第一条命令根据[逐例裁决](original_106/paired.csv)和[分层结果](original_106/summary.csv)核对图 2、图 3 和表 A9。第二条命令复算[全部 10 项配对检验](original_106/paired_significance.csv)，表 A10 展示其中 7 项。两条命令均无需病历和模型密钥。

## 运行智能体与重新评分

报告附录 C 中的单例筛查、输入准备与完整评分命令在[小组项目仓库根目录](https://github.com/MereStarter/PatientFilterAgent/tree/6f560570ddaec4e03449c7d07fff79fdd8c1d8e0)执行。请使用链接指定的提交版本，依照[完整实验复核说明](https://github.com/MereStarter/PatientFilterAgent/tree/6f560570ddaec4e03449c7d07fff79fdd8c1d8e0/results/one_shot_r1/README.md)准备文件。个人仓库仅随报告附上统计结果和复核图表所需的脚本。
