# MEGA32 case3 A 基线 panic 复现资料

单文件下载：[原始 ZIP，111,320,190 字节](https://github.com/Fengfengst123/DeepEP/releases/download/untagged-90f7acb5efbbb69f5afd/mega32-panic-case3-A-20261208-2329.zip)。

本目录在 Git 中保存同一 ZIP 的 4 个原始字节分卷，每卷不超过32 MiB；合并后与原包逐字节一致。公共 fork 不接受新的 Git LFS 对象，因此使用普通 Git 存储分卷，原始单文件同时作为本仓库 Release 附件提供。

Linux/macOS 合并与校验：

```bash
cat mega32-panic-case3-A-20261208-2329.zip.00? > mega32-panic-case3-A-20261208-2329.zip
shasum -a 256 -c mega32-panic-case3-A-20261208-2329.zip.sha256
unzip mega32-panic-case3-A-20261208-2329.zip
```

Windows 合并：

```bat
copy /b mega32-panic-case3-A-20261208-2329.zip.001+mega32-panic-case3-A-20261208-2329.zip.002+mega32-panic-case3-A-20261208-2329.zip.003+mega32-panic-case3-A-20261208-2329.zip.004 mega32-panic-case3-A-20261208-2329.zip
```

ZIP SHA256：`78e250adc039412cceac62b76bc9cc8ef0a0b7cff813060ae4625f70bf641c00`。

包内包含确切的 A 基线源码、四个第三方子仓库、原始 wheel/JIT/SDK/RDMA 库、双端用例与启动脚本、panic前后过程与结果、完整原始kdump/journal/worker/plog，以及vmcore查询输出。

网页上的[复现步骤](复现步骤.md)与[过程结果](panic前后过程与结果.md)引用的目录以解压后的包根目录为准。

**没有重新执行 NPU 用例，确定性 panic 复现尚未验证。** 完整容器镜像和9.39GB二进制vmcore未放入ZIP；版本、保存位置与获取范围均已记录。
