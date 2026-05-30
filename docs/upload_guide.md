# 上传 GitHub 简要步骤

在仓库目录下执行：

```bash
git init
git add .
git commit -m "Initial implementation of prospective safety warning"
```

在 GitHub 新建一个空仓库后，执行：

```bash
git branch -M main
git remote add origin https://github.com/<your-name>/<repo-name>.git
git push -u origin main
```

上传前请确认：

- `.env` 没有被加入版本控制；
- `outputs/` 中没有实验结果或日志；
- `third_party/` 中没有直接提交 AgentDojo 源码；
- README 中的模型、命令和实验说明与实际设置一致。
