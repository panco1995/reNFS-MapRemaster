# Alps · B 方案 / B2.3 雪山隧道路面精修

`alps/` 是原始输入。重制版位于 `alps_remastered/`，可独立打开。当前交付是雪山隧道样板和全线路面初版，不是全图美术终版。

## B2.3

- `Pass.glb` 和 `Alps.glb` 的主路 RD0384～RD0472 共用一套精修材质，包含样板前后的缓冲段。其余路段和 28 号线继续使用 2K 沥青。
- `tools/pavement.py` 生成一张共享的 4K 沥青底色图，加入骨料、轮迹、修补和裂缝。干燥路面和融雪路面分别使用 2K 法线、1K 粗糙度图。`tools/road.py` 按累计距离连续映射纹理，RD0435 上洞口以外增加湿区和路缘雪泥。磨损标线及雪泥只影响外观，不改变碰撞、抓地力或行驶路线。
- `previews/B2/` 和 `previews/B2.3/` 保存了相同相机和灯光下的前后对照。看 RD0441 的反光、RD0409 的裂缝或 RD0420 的干燥轮迹。

## B2.1 / B2.2

- `Pass.glb` 和 `Alps.glb` 的雪山隧道区域使用同一套山体与植被。`Before.glb` 仍是原始导出的对照场景。`previews/Pass_447.png` 是第一版，`previews/B2/Pass_447.png` 是同机位 B2；另有 RD0441、RD0409 和 RD0420 的对照。
- `tools/highlands.py` 将样板区岩壁和雪坡共边焊接，细分四次。开放边界保持原位，按相邻三角面高度约束位移，每轮检查子面方向。岩层用独立的片岩材质和按世界坐标变化的纹理，积雪按坡度、朝向和海拔分布。北侧远山是视觉背景，不参与道路碰撞或赛道俯视图取景。
- `tools/vegetation.py` 在细分后的雪坡上定位冷杉、灌木与碎石。冷杉使用共享树干和立体分枝网格，针叶与枝头积雪采用程序化透明裁切贴图；远处的树使用更少枝条。其余路段仍有原版贴片树林。

## 预览

用 Godot 4.8 导入 `alps_remastered/project.godot`，等待首次资源导入完成，按 F5。也可在项目根目录运行：

```sh
/Applications/Godot.app/Contents/MacOS/Godot --path alps_remastered --import
/Applications/Godot.app/Contents/MacOS/Godot --path alps_remastered
```

- `1` 重制样板，`2` 原版几何与贴图，`3` 全图主路，`4` 单独查看编号 28 的道路。样板和原版视角范围为 RD0392～RD0456，实际模型包含周围缓冲区。
- `W` / `S` 沿路移动，按住 Shift 加速。空格切换自动巡航，`R` 掉头。
- 鼠标左键拖动环视，滚轮调高度，`C` 切换预设机位，`H` 隐藏界面。默认在上方洞口朝下坡看。
- Godot 是沿中心线的检查相机，不含车辆、操控或竞速逻辑。原版对照采用统一的现代照明，不复现旧引擎的顶点烘焙光照。

Blender 也可直接导入 `Pass.glb`（重制样板）、`Before.glb`（对照）或 `Alps.glb`（全图）。文件内嵌纹理。日光、隧道点光源、路径及碰撞体由场景脚本生成，不包含在 GLB 本体中。`previews/` 中的 PNG 来自 Blender Cycles，不是 Godot 截屏。

## 数据与边界

- `tools/source.py` 解析 OBJ 的道路面，依据 UV 横向边恢复每个截面，用左右外缘的中点定义中心。按 `(1 PRIMARY)` 和 `(28 PRIMARY)` 分组，分块相接处验证坐标。两条线路独立，不能把长度直接相加当作单圈里程。路线 28 的端点接驳还需核对非 RD 对象。
- `previews/main.csv` 和 `secondary.csv` 保留源 OBJ 的 Z 向上坐标，`distance` 为重建曲线累计长度；`alps_remastered/routes.json` 用 Godot 的 Y 向上坐标 `(x,z,-y)`。长度与高程按一个模型单位约一米显示，未经真实测绘校准。
- `tools/road.py` 对两侧边界做每段四等分的三次插值，保留原始横断面端点。碰撞路面由同一边界生成，车道线不参与碰撞。局部隧道、护栏另有网格碰撞；其他原有地形、建筑、路边物件尚未配置完整碰撞。未验证车辆高速通过时的悬挂响应。
- 样板精修区包含重新生成的拱顶、洞口、内衬、照明、护栏、积雪及树木实例。全图已重建两条线路的路面，并替换部分地形材质；其余布景混合保留原网格和旧贴图，尚未精修所有路口、建筑、树林与远景。岩石、积雪、混凝土为 1K。未做全图分区加载、LOD 和真机帧率验收。

## 重新构建与验证

使用 Python 3.9+、NumPy 和 Pillow（本机版本 2.0.2、11.3.0）。在此目录执行；构建会覆盖同名生成文件，请勿在生成的 GLB 上直接保存手工编辑。

```sh
python3 tools/build.py
python3 -m unittest discover -s tools -p 'test_*.py' -v
/Applications/Godot.app/Contents/MacOS/Godot --headless --path alps_remastered --import
/Applications/Godot.app/Contents/MacOS/Godot --headless --path alps_remastered -- --verify
```

`--verify` 实例化原版、样板及全图，按原始道路间隔对中心线附近做垂直碰撞射线测试。`python3 tools/build.py --sample-only` 只更新样板和对照模型及路线数据，不更新全图。全图模式需先完成一次完整构建。

重新渲染同机位对比和全图俯视图（Blender 5.3，输出到 `previews/B2.3/`，保留前几版图片）：

```sh
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python-exit-code 1 -P tools/render.py -- Before 441
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python-exit-code 1 -P tools/render.py -- Pass 441 447 420 409
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python-exit-code 1 -P tools/render.py -- Alps top
```
