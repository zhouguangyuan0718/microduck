# 复刻版配套驱动 / Replica companion driver builds

## Duck Brain 0.25.1 飞特版

本分支从 [fanhao375 的 control.69 源码](https://github.com/fanhao375/microduck/tree/534ae3c60e5c99e555118f84c4f90ec71ff108f5) 出发，整合 Pollen Robotics 的 [daemon-v0.25.1](https://github.com/pollen-robotics/microduck/tree/daemon-v0.25.1) 和飞特本地改动。下方保留各历史版本的发布记录。本次仅发布源码，未接入公版 OTA。

- 驱动自报 `local-0251-feetech-brain.1`，`duck-ipc-proto` 的 API 为 **82**。请配套使用 [Studio 和 Duck Brain](https://github.com/zhouguangyuan0718/microduck-replica/tree/duck-brain-0.25.1/software/duck-brain)。驱动和 Studio 需同时支持[跟人视觉居中](robot/cheatsheet.md#follow-a-duck-or-a-person)。旧版手工偏角校准已移除。
- 实机增量更新替换了 `robotd`，沿用了同一轮 0.25.1 的配套服务。全新构建请从同一提交编译 `robotd`、`robotctl`、`mediad`、`autod`、`mapd`、`btd`、`tofd` 和 `padd-feetech`，避免混用其他协议版本。二进制包含构建版本信息，重新编译后的摘要会变化。
- 通过 `--walk-heading-config` 加载配套仓库的 [walk_heading.toml](https://github.com/zhouguangyuan0718/microduck-replica/blob/duck-brain-0.25.1/software/duck-brain/walk_heading.toml)。文件中同时打开直线保持与转向反馈。未传入时请先检查主配置，默认不会自动启用角速度环。直线锁定时只保留一个纠偏来源，转弯时按躯干 IMU 航向变化和速度请求调节。详见[控制设计](design/robotd-design.md#optional-straight-walk-heading-hold-on-feetech)。
- 在 ZERO 3W 仍用 `padd-feetech`（服务文件名 `padd`）、飞特串口、HD-1910
  的 50 Hz 步态、部署契约、每台独立的零位和 IMU 标定。保留
  `/etc/robot/feetech-ft5/robotd.toml` 和 `/opt/robot/feetech-ft5-r5/` 下的模型。
  避免执行官方整机安装钩子、策略初始化脚本或套用公版配置。
- `custom_only` 沿用配置中指定的技能、顺序和时长。官方 v12 去掉默认前滚翻，
  飞特显式配置的 roulade 仍可用。缺失的可选具名技能单独报告错误，
  必需步态和固定槽仍要通过契约校验。保留轮滑预设和手动起身，未为飞特接入
  公版轮滑自动起身模型。头部 IMU 仍按实际硬件启用。
- 新版服务的默认目录在 `/var/lib/robot` 下。沿用 Studio 单元时，手柄映射、地图和
  自主记录跟随 systemd 提供的 `STATE_DIRECTORY`。`--mapping-state-dir`、
  `--state-dir`、`--map` 和配置中指定的地图路径优先。更换单元前应备份原目录，
  明确迁移数据或保留原路径。不会在后台搬移、清除或合并地图。
- 表情 JSON 和音频随 `robotd/emotions` 一起构建归档。试装时检查 `[emotions] dir`
  的实际覆盖关系。保留本地人脸 RKNN 文件以及原有的语音配置和角色。
  不要将通用 padd 二进制替换到飞特服务中。

在 Linux ARM64 上准备 GStreamer 开发库、libudev、libclang、curl 和 ONNX Runtime
1.23 以上。下面的命令假设依赖已缓存，ORT_DYLIB_PATH 指向本地的 libonnxruntime.so。

```sh
export DUCK_REVISION="$(git rev-parse HEAD)"
cargo fmt --all -- --check
cargo check --locked --offline --workspace --all-targets
cargo test --locked --offline --workspace --no-fail-fast -- --test-threads=3
cargo test --locked --offline -p robotd -p duck-control -p robotd-params --no-fail-fast -- \
  --ignored --test-threads=2 --skip image15_consumer_tests
cargo build --locked --offline --release --workspace --bins
```

附加 ONNX 回归使用模拟总线。老镜像 Image15 的两项测试另需该镜像的 Python
消费者和隔离环境。配套仓库可在独立 Linux 测试环境把 `DUCK_TEST_DAEMONS` 设为
release 目录，运行 `go test ./internal/adapters/robotd -run '^TestNativeLifeFakeDaemons$'`。
它只启动模拟 robotd 和使用临时目录、私有套接字的 autod、mapd。

## 2026.12.9 源码与构建 / Source and build

[公版发布页 / Release](https://github.com/fanhao375/microduck-replica/releases/tag/microduck-software-v2026.12.9)
· [构建版本记录 / Build manifest](https://github.com/fanhao375/microduck-replica/blob/722faba834b3aba46ed41e6d17fcd16b2700a310/software/studio/deploy/controller_bundle.py#L32-L59)

| 源码 / Source | 该版使用的程序 / Binaries in this release |
| --- | --- |
| [control.69](https://github.com/fanhao375/microduck/tree/replica-control.69) · [ZIP](https://github.com/fanhao375/microduck/archive/refs/tags/replica-control.69.zip) | `robotd`, `padd-feetech`（安装名 / installed as `padd`）, `mediad` |
| [control.62](https://github.com/fanhao375/microduck/tree/replica-control.62) · [ZIP](https://github.com/fanhao375/microduck/archive/refs/tags/replica-control.62.zip) | `autod`, `mapd`, `tofd`, `btd` |

移植飞特串口时先下载 control.69。串口和分组读在
[`duck-control/src/feetech.rs`](https://github.com/fanhao375/microduck/blob/replica-control.69/duck-control/src/feetech.rs)，
舵机协议在 [`duck-control/src/hd1910.rs`](https://github.com/fanhao375/microduck/blob/replica-control.69/duck-control/src/hd1910.rs)。
本版面向 ZERO 3W，其他主板需单独核对串口、标定和相机驱动。

For a Feetech port, start with control.69. See the two files above for the serial bus,
group reads and servo protocol. The release targets ZERO 3W. Check the serial port,
calibration and camera driver on the target board.

在 Linux 上使用 Rust 1.89 或更新版本、pkg-config 和 libudev 开发包。mediad 还需要
GStreamer 1.22 或更新版本的开发包，包括 app、video、RTP、WebRTC。两个 ZIP 分开解压，
在各自含 `Cargo.lock` 的目录运行对应命令。以下为本机编译，首次构建需要下载依赖。

Use Linux, Rust 1.89+, pkg-config and libudev development files. For mediad, install
GStreamer 1.22+ development files for app, video, RTP and WebRTC. Extract each archive
separately and run the matching commands beside its Cargo.lock. These commands build for
the host and fetch dependencies on the first run.

**control.69**

```sh
cargo test --locked -p duck-control --lib feetech::
cargo build --locked --release -p robotd --bin robotd -p padd --bin padd-feetech
cargo build --locked --release -p mediad --bin mediad
```

**control.62**

```sh
cargo build --locked --release -p autod --bin autod -p mapd --bin mapd -p tof --bin tofd -p btd --bin btd
```

从 x86-64 Linux 交叉编译 ARM64 时，准备 Zig、cargo-zigbuild 和 Rust 的
`aarch64-unknown-linux-gnu` 目标。运行 `sh scripts/cross-sysroot.sh` 并在同一终端应用脚本输出的
`export` 语句。将构建命令中的 `cargo build` 换成
`cargo zigbuild --target aarch64-unknown-linux-gnu.2.31`。
自行修改后请用自己的提交号设置 `DUCK_REVISION`，重新生成安装清单和校验值。

To cross-compile for ARM64 on x86-64 Linux, prepare Zig, cargo-zigbuild and the Rust
`aarch64-unknown-linux-gnu` target. Run `sh scripts/cross-sysroot.sh` and apply its printed
`export` lines in the same shell. Replace `cargo build` in each build command with
`cargo zigbuild --target aarch64-unknown-linux-gnu.2.31`. Use your own commit for
`DUCK_REVISION` after modifying the source and regenerate the install manifest and checksums.

**验证范围 / Verification**（2026-12-15）

在 Linux 上从表中两个版本的源码交叉编译了全部七个 ARM64 程序。control.69 的
98 项飞特模块测试均通过。本次只核对源码、构建和离线测试，未验证 A7Z 实机兼容性或逐字节复现发布二进制。

All seven ARM64 binaries cross-compiled on Linux from the two source revisions above.
All 98 Feetech module tests passed on control.69. This check covered source, builds and
offline tests. A7Z hardware support and bit-for-bit reproduction of release binaries remain unverified.

## 版本对照 / Version map

Studio 的「配套驱动」页面和 `controller_bundle.py` 里写的是整理前的源码提交号。
那些提交号在这里找不到，按下表对应到本仓库的提交和 tag：

The Studio app and `controller_bundle.py` name the source commit as it was before this
history was tidied up. Those ids do not exist here; use this table instead.

| 公版软件 / Public software | 配套驱动 / Driver | 中控里写的提交 / Commit named in Studio | 本仓库提交 / Commit here | Tag |
| --- | --- | --- | --- | --- |
| 2026.12.3 | control.60（官方 0.21.1） | `4334c533` | `d2357444` | — |
| 测试包 2026.12.4-rt0232.1 | control.61（官方 0.23.2） | `2136e50b` | `9f71291d` | — |
| 测试包 2026.12.4-rt0232.2 / .3；12.8、12.9 里的 autod / mapd / tofd / btd | control.62 | `7eb719bd` | `f7ff66ad` | `replica-control.62` |
| 2026.12.8 | control.66 | `898e996f` | `288ad1a9` | — |
| 2026.12.9 准备期间 / during 2026.12.9 work | control.68 | `19116235` | `3a1bfaea` | — |
| 2026.12.9 | control.69 | `79e1cb80` | `4d60c300` | `replica-control.69` |

每个提交的文件和编出已发布二进制的那份源码逐字节相同，唯一的区别是
`duck-control/tests/fixtures/MIGRATION-PROVENANCE.md` 里一行本机路径改成了仓库名
（只影响说明文字，不进二进制）。

Each commit here has the same files, byte for byte, as the tree the released binaries were
built from, except one line of `duck-control/tests/fixtures/MIGRATION-PROVENANCE.md`, where a
local path became the repository's name (documentation only, not compiled in).

2026.12.2 及更早的公版软件用的是 control.48，不在这个分支上。

Public software 2026.12.2 and older used control.48, which is not on this branch.

## 许可 / Licenses

- 代码沿用官方仓库的 Apache-2.0（见 `LICENSE`），复刻版改动的文件头里有说明。
- `policies/`、`packaging/`、`test-data/` 等目录里的模型和数据只给离线测试用，不编进程序；
  它们的来源和各自的许可写在 `duck-control/tests/fixtures/MIGRATION-PROVENANCE.md`、
  `policies/LICENSE`、`packaging/LICENSE` 里。

- Code: Apache-2.0 as upstream (`LICENSE`); replica changes are noted in file headers.
- Models and data under `policies/`, `packaging/`, `test-data/` are offline test fixtures,
  not compiled in; their sources and licenses are in
  `duck-control/tests/fixtures/MIGRATION-PROVENANCE.md`, `policies/LICENSE` and
  `packaging/LICENSE`.
