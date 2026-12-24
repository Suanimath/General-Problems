# 跨领域选题与公开基准 · 合并版

本卷汇集初选83题、专项调研9题和扩展173题。共265个问题，73个细分标签。以研究问题为单位，同一数据集可支持不同目标。条目之间存在交叉，数量不代表独立数据集或原创发现。

F01–F06源自专项调研，F07–F09保留专项调研指出的既有研究边界。B为本轮扩展，A沿用前版编号。箭头左侧是观察方式或方法线索，部分是待检验的类比。右侧是选题，最后一栏记录评价建议与限制。

已有评测指找到同类任务的评估协议、竞赛或公开结果。数据可用指查到相关数据说明，具体字段、权限与任务切分仍需检查。相邻研究仅支持部分问题。缺关键观测表示本轮未找到整套配对数据。生产案例含企业自报。A组沿用前版的临床、现场、仿真等标签。

数字按来源原口径摘录，未下载全量数据或复跑。部分出版商页面当前无法直接打开，保留前版来源及可找到的补充链接。数据规模不等于算法表现，低误差不自动代表节省成本。部分内容来自预印本。未做全面专利或新颖性审查。

## 跨领域索引

- **校准漂移**　F01 B001 B015 B031 B063。结构、环境与传感器都在变。只有独立校准记录才能把传感器老化与被测物变化分开。
- **借已知事件校准**　F02 A54 B002 B036 B034。维修、过桥和降雨提供可对时事件。看参照站是否独立、事件时间能否在预测时获得。
- **从混合信号数个体**　F03 B056 B052 B064 B081。数量、方向、身份和混合比例是四种标签。存在参考个体或独立事件记录时才可逐个核对。
- **从总表读出支路**　F04 B018 B021 B012 B013。电表、水表、泵阀和轴承都有总量观测。核对分量参照是直接测得还是推算。
- **少量边界观测反推内部**　F05 B010 B049 B075 B102。同一出口信号可能来自不同空间分布。查看是否有内部测量或独立成像。
- **移动遮挡与扫描**　F06 B022 B023 B024。区分遮挡发生、功率变化和故障组件位置，核对时间分辨率及检验标签能否对齐。
- **生产良率与损失**　B162 B163 B164 B165 B166 A64。一次通过率、损失减少、材料成本、收率波动和最终良率必须分别记录。
- **仿真到制造**　B105 B110 B111 A63 A65。几何误差、力学复核、版图后仿真和实物通过率分属不同环节。

## 专项调研主线

<a id="f01"></a>

### F01　结构 · 相邻研究　射电天文闭合量 → 探头漂移时还能发现板材损伤吗？

户外铝板约4.5年、8路径。单路径相邻状态分类LDA 84.2%、CNN 82.6%，训练已见双方类别。另有2012–2020水箱导波记录，非同板复测

同通道预算的月误报和首次发现延迟。缺逐探头漂移真值

[来源](<https://file.techscience.com/files/onlinefirst/2026/11.5/TSP_SDHM_88197/TSP_SDHM_88197.pdf#page=1>)　[补查1](<https://zenodo.org/records/18879904>)　[户外导波实测及标签](<https://github.com/SmartDATA-Lab/Long_Term_Guided_Waves>)　[实测数据论文](<https://www.nature.com/articles/s41597-025-05300-5>)　[监督学习对照研究，第 3 节](<https://file.techscience.com/files/onlinefirst/2026/11.5/TSP_SDHM_88197/TSP_SDHM_88197.pdf>)　[另一项自编码器研究](<https://www.techscience.com/sdhm/v20n6/69266/html>)　[Open Guided Waves 变温复合板数据](<https://doi.org/10.6084/m9.figshare.c.4488089.v1>)　[射电闭合成像](<https://iopscience.iop.org/article/10.3847/1538-4357/aab6a8>)　[压电粘结层退化补偿](<https://journals.sagepub.com/doi/10.1177/1475921713500516>)　[压电网络自诊断](<https://journals.sagepub.com/doi/10.1155/2015/207303>)

<a id="f02"></a>

### F02　水务 · 相邻研究　地震双差定位 → 已修漏点能否帮助定位下一处暗漏？

BattLeDIM原赛冠军真阳性率56.52%、3次误报、经济分264873欧元。虚拟L-Town，2018维修记录、2019评测。A54为后续论文结果

固定召回下巡查管长。禁止使用待测漏点的未来工单

[来源](<https://battledim.ucy.ac.cy/?page_id=144>)　[补查1](<https://battledim.ucy.ac.cy/?page_id=270>)　[补查2](<https://zenodo.org/records/4017659>)　[BattLeDIM 官方任务](<https://battledim.ucy.ac.cy/?page_id=33>)　[地震双差定位](<https://www.usgs.gov/publications/a-double-difference-earthquake-location-algorithm-method-and-application-northern>)　[比赛论文](<https://pure.tudelft.nl/ws/portalfiles/portal/143790946/_ASCE_WR.1943_5452.0001601.pdf>)　[主办方评分代码](<https://github.com/KIOS-Research/BattLeDIM>)　[独立现场实验资料](<https://zenodo.org/records/7255403>)　[用 2018 年维修流量变化校准检测器的公开研究](<https://ricardo-marquez.com/papers/battledim-l-town.pdf>)

<a id="f03"></a>

### F03　生态 · 相邻研究　光子反聚束 → 群鸣中有多少只鸟在发声？

BioDCASE 2026 T6在册数MAE冠军9.17、基线24.50。大红鹳分别20和69只

按新鸟舍计误差。无逐只发声真值，静默鸟不可由声源数直接计入

[来源](<https://biodcase.github.io/challenge2026/task6-results>)　[光学中的光子反聚束计数](<https://pmc.ncbi.nlm.nih.gov/articles/PMC9363020/>)　[BioDCASE 2026 Task 6](<https://biodcase.github.io/challenge2026/task6>)　[公开数据卡](<https://huggingface.co/datasets/Emreargin/BioDCASE2026_Bird_Counting>)　[澳洲麻鳽研究](<https://ace-eco.org/vol19/iss1/art16/>)　[声源最少数量专利](<https://patents.google.com/patent/US11408971B1/en>)　[开源频谱方法](<https://github.com/Yunevda/biodcase2026-population-estimation>)　[PolyBirdMix](<https://zenodo.org/records/21327325>)

<a id="f04"></a>

### F04　电池 · 数据可用　生态多样性 → 并联电池实际由几条支路分担负荷？

斯坦福4并联、54种工况、1秒采样，有支路电流和温度。有效支路数尚无统一榜单

只用端口信号时的区间覆盖与宽度。支路电流仅作标签，环流单列

[来源](<https://pangea.stanford.edu/ERE/pdf/OnoriPDF/Journals/91.pdf#page=1>)　[二阶 Hill 多样性](<https://dash.harvard.edu/bitstream/handle/1/11148822/Chao2013.pdf?sequence=1#page=13>)　[斯坦福四并联实验](<https://data.mendeley.com/datasets/zh58byr53c/2>)　[原研究](<https://www.sciencedirect.com/science/article/pii/S2352152X24003670>)　[支路状态观测器](<https://its.berkeley.edu/node/4991>)　[利用端口量和荷电状态预测分流的 LSTM](<https://www.sciencedirect.com/science/article/pii/S2352152X22015432>)　[利用电流分布检测故障的研究](<https://www.nature.com/articles/s44172-025-00543-x>)

<a id="f05"></a>

### F05　农业 · 缺关键观测　油井示踪 → 只测地下滴灌两端能定位缺水管段吗？

查到堵塞与水头损失研究。仍缺同步的入口标记、末端切换、出口时序、分段实测流量

定位米数、分段流量误差。相同总缺水量需对应不同位置

[来源](<https://scispace.com/pdf/assessment-of-clogging-effects-on-lateral-hydraulics-1jleofwp4x.pdf#page=3>)　[井下示踪专利](<https://patents.google.com/patent/US8949029B2/en>)　[已有研究用流量与水头损失估计堵塞位置](<https://agris.fao.org/search/en/records/65df99c57c7033e84bee6411>)　[施肥推进时间](<https://www.mdpi.com/2311-7524/8/12/1103>)　[地下滴灌瞬变通气诊断](<https://patents.google.com/patent/CN102323017B/zh>)　[压力补偿滴头实测研究](<https://www.scielo.br/j/rbeaa/a/bnqNKVy3fb8kL8nTZ7myJmD/?lang=en>)　[Leak-Coffee](<https://zenodo.org/records/22004925>)　[LDDIS-SYNTHETIC](<https://zenodo.org/records/22740227>)

<a id="f06"></a>

### F06　光伏 · 缺关键观测　食双星遮掩成像 → 能借清扫机器人阴影定位异常组件吗？

有两类组件的并网遮挡实测，也有屋顶遮挡分类研究。仍缺同步轨迹、组串电参量和逐板独立检验

前K块命中率、复检块数。旁路切换和清洗效果会混入

[来源](<https://www.sciencedirect.com/science/article/pii/S0038092X23001494>)　[补查1](<https://arxiv.org/abs/2611.00917>)　[食双星成像](<https://academic.oup.com/mnras/article/213/2/129/983454>)　[遮光与电气测试专利](<https://patents.google.com/patent/US10439553B2>)　[光伏巡检专利](<https://patents.google.com/patent/CN116865671B/zh>)　[屋顶光伏公开数据](<https://zenodo.org/records/7828879>)


## 专项调研近邻

<a id="f07"></a>

### F07　芯片 · 相邻研究　摩擦学 → 晶圆抛光的机台信号能揭示局部去除不均吗？

PHM 2016预测材料去除率，分区压力调制已有专利。公开任务不能直接验证局部摩擦

去除率误差、片内不均匀度。另需分区真值

[来源](<https://phmsociety.org/wp-content/uploads/2016/05/PHM16DataChallengeCFP.pdf#page=3>)　[US12440942B2](<https://patents.google.com/patent/US12440942B2/en>)

<a id="f08"></a>

### F08　粮储 · 相邻研究　热传导 → 能从稀疏粮温提前发现局部结露吗？

新疆8座小麦平房仓，3DCNN与TFT结合7天气象预报。附件另列二氧化碳定位专利，二者标签不同。仓内热点定位仍需独立空间真值

提前小时、每仓误报。须核对未来使用的是预报还是实况

[来源](<https://nyjxxb.ijournals.cn/jcsam/article/html/20250751>)　[CN103323571A](<https://patents.google.com/patent/CN103323571A/zh>)

<a id="f09"></a>

### F09　医疗 · 数据可用　呼吸力学 → 只靠呼吸机波形能否估计吸气努力？

MIME生理验证中逐呼吸平均差0.4 cmH₂O，一致性界限−3.4至4.2，另有含食管压力的公开数据说明

跨患者压力误差、事件一致性。食管压不能同时作输入与参照

[来源](<https://pmc.ncbi.nlm.nih.gov/articles/PMC13799169/>)　[补查1](<https://link.springer.com/article/10.1186/s13054-026-06292-3>)　[带食管压的公开小样本数据说明](<https://www.nature.com/articles/s41597-025-06364-z>)


## 扩展选题

<a id="b001"></a>

### B001　结构 · 数据可用　模态分析 → 能从桥梁季节性频移中辨别结构损伤吗？

KU Leuven Z24，长期环境与振动监测及渐进损伤试验

跨季节误报、最小可检损伤。温度变化会移动固有频率

[来源](<https://bwk.kuleuven.be/bwm/z24>)

<a id="b002"></a>

### B002　结构 · 数据可用　众包振动 → 普通手机过桥能复原哪些桥梁自振频率？

金门大桥研究，受控采集102次过桥，另有72次网约车过桥记录

相对固定传感器频率误差、所需车次。车辆共振需单列

[来源](<https://www.nature.com/articles/s44172-022-00025-4>)

<a id="b003"></a>

### B003　交通 · 相邻研究　地震学 → 沿路通信光纤能否估计车速和车型？

分布式声学感测DAS车辆检测分类论文

逐车速度误差、拥堵漏计。需同步视频或雷达参照

[来源](<https://ieeexplore.ieee.org/document/8943448/>)

<a id="b004"></a>

### B004　轨道 · 数据可用　车辆动力学 → 轴箱加速度能否定位重复出现的轨道异常？

OnboardEU轻轨车辆与轨道交互加速度数据目录

重复定位误差、每公里误报。检修标签需核对

[来源](<https://zenodo.org/records/16980643>)

<a id="b005"></a>

### B005　道路 · 相邻研究　惯性测量 → 手机能否替代专用车估计路面平整度？

交通研究报告，智能手机与国际平整度指数IRI

跨车型IRI误差。速度与悬架是混杂因素

[来源](<https://rosap.ntl.bts.gov/view/dot/73592>)

<a id="b006"></a>

### B006　结构 · 数据可用　断裂力学 → 混凝土表面细裂缝能否在复杂背景中检出？

SDNET2018，桥面、墙体、路面约5.6万图块

按原结构留出。裂缝有无标签不等于宽度真值

[来源](<https://pmc.ncbi.nlm.nih.gov/articles/PMC6247444/>)

<a id="b007"></a>

### B007　铸造 · 数据可用　射线成像 → 铸件内部孔隙能自动筛出吗？

GDXray铸件子集，提供工业X射线图像

每件误报、缺陷召回。同一零件不同角度需同组

[来源](<https://github.com/computervision-xray-testing/GDXray>)

<a id="b008"></a>

### B008　制造 · 数据可用　摩擦磨损 → 铣削信号能否测出刀具后刀面磨损？

NASA Milling Wear，多工况刀具磨损记录

磨损毫米误差、换刀提前量。按整把刀拆分

[来源](<https://data.nasa.gov/dataset/milling-wear>)

<a id="b009"></a>

### B009　制造 · 已有评测　剩余寿命 → 换一把新刀还能预测何时达到磨损上限吗？

PHM 2010刀具磨损竞赛，研究常用逐刀315次切削记录

剩余切削次数、过晚更换率。磨损阈值另列

[来源](<https://fileserver-az.core.ac.uk/download/pdf/80689194.pdf#page=101>)

<a id="b010"></a>

### B010　焊接 · 数据可用　声发射 → 能从焊接声音识别焊道质量变化吗？

激光焊声发射与光学相干断层成像对照研究

沿焊缝定位误差。表面几何不覆盖全部内部缺陷

[来源](<https://www.utupub.fi/items/e044d400-5c62-41b4-9f16-0c4ef026528d>)

<a id="b011"></a>

### B011　注塑 · 数据可用　多目标优化 → 能否从工艺设置预判注塑件外观与能耗？

聚丙烯实测，10项外观缺陷指标及周期、能耗、重量

合格件能耗、一次通过率。按工艺批次留出

[来源](<https://zenodo.org/records/23684263>)

<a id="b012"></a>

### B012　液压 · 数据可用　系统辨识 → 压力流量能区分蓄能器、泵和阀的退化吗？

UCI液压台架2205个工作循环，多部件状态标签

每部件召回、联合故障识别。相邻循环高度相关

[来源](<https://archive.ics.uci.edu/dataset/447/condition%2Bmonitoring%2Bof%2Bhydraulic%2Bsystems>)

<a id="b013"></a>

### B013　制造 · 数据可用　旋转机械 → 电机电流能否替代振动计辨别轴承损伤？

Paderborn轴承库，电流与振动、人工及真实损伤

未见轴承召回。人工损伤迁移到自然损伤需单报

[来源](<https://mb.uni-paderborn.de/kat/forschung/bearing-datacenter/data-sets-and-download>)

<a id="b014"></a>

### B014　风电 · 数据可用　阶次分析 → 风机变速工况下能否发现齿轮箱异常？

NREL齿轮箱状态监测，健康与损伤台架数据

相同载荷下误报、跨机组召回。台架不代表风场

[来源](<https://data.openei.org/submissions/738>)

<a id="b015"></a>

### B015　传感 · 数据可用　长期校准 → 气体传感阵列老化后还能识别气体吗？

UCI Gas Sensor Array Drift，36个月分批采样

未来批次宏F1、重标次数。禁止混洗时间

[来源](<https://archive.ics.uci.edu/dataset/224/gas%2Bsensor%2Barray%2Bdrift%2Bdataset>)

<a id="b016"></a>

### B016　传感 · 数据可用　湍流输运 → 间歇混合气体中能否分辨各组分？

风洞湍流混合气体阵列数据论文

浓度误差或混合类别F1。入口配比与局部实测需分清

[来源](<https://www.sciencedirect.com/science/article/pii/S2352340915000335>)

<a id="b017"></a>

### B017　冶金 · 数据可用　负荷建模 → 钢厂用电峰值能否提前预报？

UCI Steel Industry Energy Consumption，35040条记录

峰值误差、需量费用。预测时不能读同刻负荷派生量

[来源](<https://www.archive.ics.uci.edu/dataset/851/steel%2Bindustry%2Benergy%2Bconsumption>)

<a id="b018"></a>

### B018　建筑 · 数据可用　盲源分离 → 总电表能分辨哪件电器耗电吗？

UK-DALE，5户总表和分表记录

跨住宅电量误差、启停F1。避免同户相邻窗口泄漏

[来源](<https://pmc.ncbi.nlm.nih.gov/articles/PMC4432654/>)

<a id="b019"></a>

### B019　建筑 · 已有评测　热力学诊断 → 空调耗电异常来自阀门还是传感器？

LBNL FDD，涵盖多类建筑暖通设备与故障工况

故障隔离准确率、每天误报。模拟和实测分别统计

[来源](<https://faultdetection.lbl.gov/data/>)

<a id="b020"></a>

### B020　建筑 · 数据可用　守恒关系 → 二氧化碳与环境信号能估算室内人数吗？

UCI Room Occupancy Estimation，环境传感与人数标签

人数MAE、换房间误差。通风量会改变浓度

[来源](<https://archive.ics.uci.edu/dataset/864/room%2Boccupancy%2Bestimation>)

<a id="b021"></a>

### B021　水务 · 数据可用　信号解混 → 一只水表能分出淋浴和洗衣耗水吗？

WEUSEDTO，住户总表与各用水设备记录

分项升数误差、并发事件召回。分表只作参照

[来源](<https://github.com/Water-End-Use-Dataset-Tools/WEUSEDTO>)

<a id="b022"></a>

### B022　光伏 · 数据可用　半导体发光 → 电致发光图像能识别失效电池片吗？

ELPV，2624张300×300电池片图像。相关CNN研究平均准确率88.42%

跨组件缺陷识别。专家标注不能直接换算发电损失

[来源](<https://github.com/zae-bayern/elpv-dataset>)　[补查1](<https://arxiv.org/abs/1807.02894>)

<a id="b023"></a>

### B023　光伏 · 数据可用　热成像 → 无人机红外图能区分热斑和遮挡吗？

InfraredSolarModules，2万张24×40红外图

按电站留出，每兆瓦误报和复检成本

[来源](<https://github.com/RaptorMaps/InfraredSolarModules>)

<a id="b024"></a>

### B024　光伏 · 数据可用　云运动估计 → 天空相机能提前提示光伏出力骤降吗？

CloudCV每10秒天空图像，需核对同站辐照字段

提前分钟、骤降召回。辐照与电站输出分开

[来源](<https://data.nlr.gov/submissions/248>)

<a id="b025"></a>

### B025　电力 · 相邻研究　油中溶解气体 → 能否区分变压器放电和过热故障？

IEC TC10相关故障诊断研究，案例级标签

少数故障召回、拒判率。查重同一设备样本

[来源](<https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/hve2.12059>)

<a id="b026"></a>

### B026　电池 · 数据可用　随机负载 → 实际使用片段能否预测容量衰减？

NASA Randomized Battery Usage，随机负荷与参考循环

按整芯留出容量误差。不能提前读下一次参考测试

[来源](<https://data.nasa.gov/dataset/randomized-battery-usage-1-random-walk>)

<a id="b027"></a>

### B027　电池 · 数据可用　量热学 → 故障电芯释放的热量有多少来自喷出物？

Battery Failure Databank量热记录，按试验字段核对

分项热量误差。不同试验装置不可直接混合

[来源](<https://nrel.sitefinity.cloud/transportation/battery-failure>)

<a id="b028"></a>

### B028　电池 · 数据可用　热反演 → 壳外观测能否反映电芯内部温度和压力变化？

圆柱电芯内部温度和气压实测数据，限异常工况

峰值误差、时间滞后。须有同步外部观测

[来源](<https://data.mendeley.com/datasets/rgfhdhcd9k/2>)

<a id="b029"></a>

### B029　灾害 · 已有评测　雷达散射 → 云下能否识别新增洪水淹没区？

Sen1Floods11，11场洪水，人工和弱标签并存

独立洪水事件交并比。常年水体单列

[来源](<https://github.com/cloudtostreet/Sen1Floods11/blob/master/README.md>)

<a id="b030"></a>

### B030　地学 · 已有评测　地貌变化 → 多光谱影像能否定位新滑坡？

Landslide4Sense训练3799、验证245、测试800图块。后续研究开发集F1为84.07、mIoU为76.07

跨区域像素F1。相邻山体不能跨组

[来源](<https://huggingface.co/datasets/ibm-nasa-geospatial/Landslide4sense>)　[补查1](<https://arxiv.org/abs/2312.16717>)　[补查2](<https://zenodo.org/records/10463239>)

<a id="b031"></a>

### B031　地学 · 已有评测　雷达干涉 → 火山地表形变和大气伪影能分开吗？

Hephaestus基准页列ResNet18精确率79.9%、召回84.6%、F分数82.2%

按火山留出。分类分数不能代替形变掩模精度

[来源](<https://roc-hci.github.io/NADBenchmarks/Hephaestus.html>)

<a id="b032"></a>

### B032　灾害 · 已有评测　图网络 → 灾后哪些道路和房屋被洪水影响？

SpaceNet 8，道路、建筑及受淹状态联合任务

道路连通性、受淹F1。遥感受淹不等于可通行性

[来源](<https://openaccess.thecvf.com/content/CVPR2022W/EarthVision/papers/Hansch_SpaceNet_8_-_The_Detection_of_Flooded_Roads_and_Buildings_CVPRW_2022_paper.pdf#page=5>)　[补查1](<https://www.spacenet.ai/sn8-challenge/>)

<a id="b033"></a>

### B033　灾害 · 数据可用　变化检测 → 灾前后影像能分级建筑损坏吗？

xBD，850736个建筑标注

按灾害留出分级F1。标注数量不是独立灾害数

[来源](<https://arxiv.org/abs/1911.09296>)

<a id="b034"></a>

### B034　水文 · 已有评测　雪水当量 → 山区多少融雪水储量还没有释放？

Snowcast Showdown，20周逾42000个SWE真值，冠军RMSE 3.88（赛题单位）、R² 0.70

雪水当量RMSE。雪深需要密度才能换算

[来源](<https://drivendata.co/blog/swe-winners>)

<a id="b035"></a>

### B035　水文 · 数据可用　卫星反射测量 → 导航卫星反射能否估算表层土壤水分？

UCAR与CU的CYGNSS土壤湿度产品

独立地面站偏差。训练用卫星产品不宜作独立验证

[来源](<https://data.ucar.edu/harvest/object/c4798627-b951-405a-b620-82e7c2fc5a91/html>)

<a id="b036"></a>

### B036　气象 · 数据可用　微波衰减 → 通信链路能否变成城市雨量计？

OpenMRG，哥德堡微波链路、雷达和雨量计

按暴雨留出毫米误差。湿天线和路径积分影响结果

[来源](<https://zenodo.org/records/6673751>)

<a id="b037"></a>

### B037　海洋 · 相邻研究　激光测距 → 少量卫星激光轨迹能否校准近岸水深？

ICESat-2浅水测深资料，需另配区域测深参照

跨水域深度误差。浑浊区可见深度有限

[来源](<https://iho.int/uploads/user/pubs/bathy/B_13_Ed100_032024.pdf#page=32>)

<a id="b038"></a>

### B038　海洋 · 数据可用　水声成像 → 浑水中前视声呐能否识别水下垃圾？

多波束前视声呐数据论文

按航次留出目标召回。近邻帧重复

[来源](<https://www.nature.com/articles/s41597-022-01854-w>)

<a id="b039"></a>

### B039　海洋 · 已有评测　被动声学 → 航道周围能否检出北大西洋露脊鲸叫声？

DCLDE 2024加拿大水域监测任务

每天误报下的召回。无叫声不代表无鲸

[来源](<https://www.dclde2024.com/data-sets/>)

<a id="b040"></a>

### B040　海洋 · 数据可用　声纹分析 → 水下录音能否区分船舶类型？

DeepShip，约47小时实录、4类船舶

按船只或航次留出。海况与航道可能暴露类别

[来源](<https://www.sciencedirect.com/science/article/pii/S0957417421007016>)

<a id="b041"></a>

### B041　海运 · 数据可用　船舶阻力 → 能否从实航工况估计油耗？

Zenodo实航燃料消耗预测论文数据

跨航次吨数误差。节省燃料需另做对照

[来源](<https://zenodo.org/records/13846854>)

<a id="b042"></a>

### B042　海洋 · 数据可用　涡旋动力学 → 卫星高度场能识别哪些中尺度海洋涡旋？

PhyEddy-Net全球中尺度涡旋数据

中心位置、半径与轨迹误差。自动标签有算法偏差

[来源](<https://data.mendeley.com/datasets/rh6wtx3hyr/2>)

<a id="b043"></a>

### B043　环境 · 已有评测　光谱解混 → 漂浮塑料能否与海藻、浪花分开？

MARIDA，Sentinel-2海漂垃圾多光谱数据

垃圾类别F1、跨海岸误报。混合像素需单列

[来源](<https://github.com/marine-debris/marine-debris.github.io/blob/main/README.md>)　[补查1](<https://github.com/marine-debris/marine-debris.github.io/blob/main/README.md?plain=1>)

<a id="b044"></a>

### B044　林业 · 已有评测　雷达与激光测高 → 能否估计每公顷地上生物量？

BioMassters，芬兰卫星时序与激光推算参照。逐图RMSE再平均，基线101.98、冠军27.63

跨区域吨/公顷RMSE。激光估计也有误差

[来源](<https://papers.neurips.cc/paper_files/paper/2023/hash/40daf2a00278c4bea1b26cd4c8a654f8-Abstract-Datasets_and_Benchmarks.html>)　[补查1](<https://drivendata.co/blog/biomass-winners>)

<a id="b045"></a>

### B045　林业 · 数据可用　几何分割 → 密林里相邻树冠能否逐棵分开？

NEON Tree Crown评测数据，遥感与树冠标注

按站点留出实例召回。被遮挡下层树单列

[来源](<https://zenodo.org/records/5914554>)

<a id="b046"></a>

### B046　农业 · 已有评测　地籍图像分析 → 卫星能否自动划分相邻农田？

AI4Boundaries，欧洲农田地块边界

地块F1、边界米数偏差。登记边界与种植边界可能不同

[来源](<https://essd.copernicus.org/articles/15/317/2023/>)

<a id="b047"></a>

### B047　农业 · 已有评测　密集目标检测 → 怎样在各国不同麦田统计麦穗？

Global Wheat Head Detection 2021，多地区图像

跨地区计数MAE。穗数不能直接换算产量

[来源](<https://www.global-wheat.com/gwhd.html>)

<a id="b048"></a>

### B048　农业 · 已有评测　遮挡计数 → 果园照片中能数清多少苹果？

MinneApple，1000张图像、超41000个实例

图内计数误差。背面未见果不能直接算入

[来源](<https://rsn.umn.edu/projects/orchard-monitoring/minneapple>)

<a id="b049"></a>

### B049　食品 · 数据可用　无损光谱 → 能否在不开果时估计芒果糖度与硬度？

Wageningen芒果感测数据，Brix与硬度参照

跨批次糖度及硬度误差。品种和储藏天数混杂

[来源](<https://research.wur.nl/en/datasets/dataset-sensing-potential-in-the-food-supply-chain-mango/>)

<a id="b050"></a>

### B050　畜牧 · 数据可用　步态动力学 → 奶牛活动记录能反映跛行程度吗？

CowScreeningDB，兽医标签，平均每头6.7小时

跨牛召回、每群每天误报。时间窗不独立

[来源](<https://www.sciencedirect.com/science/article/pii/S0168169923008888>)

<a id="b051"></a>

### B051　生态 · 相邻研究　声谱分析 → 蜂箱声音能否提示蜂王缺失？

Bee Together研究汇总蜂群及蜂王状态相关音频

按蜂箱留出，另查开箱操作引起的声音变化

[来源](<https://www.mdpi.com/1424-8220/24/18/6067>)

<a id="b052"></a>

### B052　渔业 · 已有评测　声呐跟踪 → 洄游鱼群经过断面时怎样避免重复计数？

Caltech Fish Counting 2022声呐视频

方向分开计数MAE、折返重复率

[来源](<https://data.caltech.edu/records/g945x-41103>)

<a id="b053"></a>

### B053　生态 · 已有评测　个体重识别 → 换相机后还能认出同一只野生动物吗？

WildlifeReID-10k，跨物种个体重识别

新个体拒识率、检索首位准确率。背景不可泄漏

[来源](<https://arxiv.org/abs/2406.09211>)

<a id="b054"></a>

### B054　生态 · 数据可用　相机陷阱 → 能否从大量空帧中筛出稀有动物？

Snapshot Serengeti，带物种标签的野外图像

按机位留出稀有种召回、每千帧人工量

[来源](<https://lila.science/datasets/snapshot-serengeti>)

<a id="b055"></a>

### B055　生态 · 已有评测　翼振声学 → 廉价麦克风能否在噪声里听见蚊虫？

HumBugDB，蚊虫声学检测与分类

每小时误报、跨设备召回。录音时长不等于个体数

[来源](<https://arxiv.org/abs/2110.07607>)

<a id="b056"></a>

### B056　生态 · 相邻研究　阵列测向 → 多只鸟同时鸣叫时能确定声源方向吗？

鸟鸣阵列定位研究，与鸟舍数量任务独立

方位角误差、重叠声召回。注意反射声

[来源](<https://www.isca-archive.org/interspeech_2016/suzuki16b_interspeech.pdf#page=1>)

<a id="b057"></a>

### B057　农业 · 数据可用　土壤光谱 → 能否减少土壤有机碳化验？

LUCAS 2018表土18984份样本的理化属性，光谱需按版本配对

按区域留出有机碳误差。样本深度与光谱批次需一致

[来源](<https://esdac.jrc.ec.europa.eu/content/lucas-2018-topsoil-data>)

<a id="b058"></a>

### B058　食品 · 相邻研究　光谱分析 → 不同产地橄榄油中能否识别掺混？

橄榄油与葵花籽油等掺混研究

独立产地检出限、误判率。人工配比范围有限

[来源](<https://pmc.ncbi.nlm.nih.gov/articles/PMC13565639/>)

<a id="b059"></a>

### B059　食品 · 数据可用　声发射 → 能否从烘焙机声音识别咖啡一爆？

社区数据，10秒WAV音频块和一爆标记

跨烘焙批次起点误差。块标签不一定精确到秒

[来源](<https://huggingface.co/datasets/syamaner/coffee-first-crack-audio>)

<a id="b060"></a>

### B060　纺织 · 数据可用　周期纹理 → 不同织纹上能否找出细微断纱和疵点？

AITEX织物图像及缺陷掩模

按布卷留出，每百米误报与漏检

[来源](<https://www.aitex.es/afid/>)

<a id="b061"></a>

### B061　造纸 · 相邻研究　稀有事件预测 → 过程信号能否提前预警纸机断纸？

纸浆造纸多传感器断纸数据研究

每班误报与提前时间。断纸后的停机信号不得进入预测

[来源](<https://www.mdpi.com/1424-8220/24/15/5009>)

<a id="b062"></a>

### B062　医疗 · 数据可用　脉搏波 → 能否从光电容积波推断血压趋势？

PulseDB，5361名受试者的波形与参照血压

按患者分离，绝对误差和偏差。个体校准与无校准分报

[来源](<https://pmc.ncbi.nlm.nih.gov/articles/PMC9944565/>)

<a id="b063"></a>

### B063　医疗 · 数据可用　惯性去噪 → 剧烈活动时手表能否准确测心率？

PPG-DaLiA，15人日常活动的生理和运动信号

跨人每分钟心搏误差。按活动强度分层

[来源](<https://archive.ics.uci.edu/dataset/495/ppg-dalia>)

<a id="b064"></a>

### B064　医疗 · 已有评测　盲源分离 → 母体腹部心电能否分离胎儿心搏？

PhysioNet 2013非侵入胎儿心电竞赛

胎儿心率及搏间期误差。按孕妇分组

[来源](<https://moody-challenge.physionet.org/2013/>)

<a id="b065"></a>

### B065　医疗 · 已有评测　节律分析 → 单导联心电能否提示夜间呼吸暂停？

Apnea-ECG，学习与测试各35条记录

逐分钟灵敏度、整夜负担误差。记录数与患者数区分

[来源](<https://physionet.org/content/apnea-ecg/1.0.0/>)

<a id="b066"></a>

### B066　医疗 · 已有评测　声学 → 心音能否识别需要进一步评估的杂音？

PhysioNet 2022，杂音判断及临床结局两项任务

加权准确率、成本。多听诊点按同一受试者分组

[来源](<https://physionet.org/content/challenge-2022/1.0.0/papers/>)

<a id="b067"></a>

### B067　医疗 · 数据可用　步态力学 → 足底受力能量化帕金森步态变化吗？

PhysioNet，93名患者及对照的垂直地面反力记录

步时变异、跨人分类。行走速度会影响结果

[来源](<https://archive.physionet.org/physiobank/database/gaitpdb/?C=S>)

<a id="b068"></a>

### B068　医疗 · 数据可用　突变检测 → 长程头皮脑电能否及时标出癫痫发作？

CHB-MIT，扩展记录198次发作，原23例182次

每小时误报和起始延迟。发作检测与提前预测分开

[来源](<https://www.physionet.org/content/chbmit/1.0.0/chb13/>)

<a id="b069"></a>

### B069　医疗 · 数据可用　调制分析 → 脉搏波能否在缺少呼吸带时估计呼吸频率？

BIDMC，53段记录和两位标注者的呼吸参照

每分钟呼吸次数误差、无法读数占比。注意人工分歧

[来源](<https://physionet.org/content/bidmc/1.0.0/>)

<a id="b070"></a>

### B070　教育 · 数据可用　眼动序列 → 阅读时的回视模式能否跨读者复现？

ETDD70，70名读者，两组各35人

按读者和文本留出。语言差异会影响泛化

[来源](<https://zenodo.org/records/13332134>)

<a id="b071"></a>

### B071　医疗 · 已有评测　边界分割 → 普通足部照片能否稳定圈定溃疡区域？

DFUC 2022足部溃疡图像分割挑战

Dice、边界偏差。缺尺寸参照时不能换算真实面积

[来源](<https://dfuc2022.grand-challenge.org/dataset/>)

<a id="b072"></a>

### B072　听力 · 已有评测　心理声学 → 不同助听器处理后使用者能听懂多少？

Clarity CPC3最佳系统RMSE 24.98%，较HASPI低4.49个百分点

按听者和设备留出。可懂度和音质偏好分开

[来源](<https://nottingham-repository.worktribe.com/output/63787096>)

<a id="b073"></a>

### B073　医疗 · 已有评测　听诊信号分解 → 能区分爆裂音和哮鸣音吗？

ICBHI 2017，6898个呼吸周期，其中1864个含爆裂音的单类周期

按患者和设备留出，分类灵敏度与特异度

[来源](<https://bhichallenge.med.auth.gr/ICBHI_2017_Challenge>)

<a id="b074"></a>

### B074　感知 · 相邻研究　射频成像 → 光线差或遮挡时无线信号能否追踪动作？

MIT RF-Pose以视觉监督无线姿态识别

跨房间关节点误差。训练参照在遮挡时可能缺失

[来源](<https://rfpose.csail.mit.edu/>)

<a id="b075"></a>

### B075　光学 · 已有评测　瞬态光传输 → 墙面反射光能否还原拐角后的形状？

NLoS Benchmark，参考观测与评测工具

形状距离、采集和重建时间。仿真和实拍分开

[来源](<https://nlos.cs.uni-bonn.de/>)

<a id="b076"></a>

### B076　成像 · 已有评测　运动积分 → 一张拖影照片能恢复哪些细节？

GoPro去模糊，3214对模糊与清晰图

PSNR、感知质量与速度。合成长曝光与实拍区分

[来源](<https://ijcai.org/proceedings/2024/108>)

<a id="b077"></a>

### B077　成像 · 已有评测　异步视觉 → 逆光驾驶时事件相机能否恢复深度？

DSEC，53段不同照明的行驶序列

视差误差、失效像素比例、延迟。按路线拆分

[来源](<https://dsec.ifi.uzh.ch/>)

<a id="b078"></a>

### B078　成像 · 数据可用　水下光传输 → 结合距离能否恢复潜水影像颜色？

Sea-thru，水下RGB及距离信息

色卡误差、跨水体表现。无色卡不能只凭鲜艳度判断

[来源](<https://ieeexplore.ieee.org/document/8954437/>)

<a id="b079"></a>

### B079　文博 · 已有评测　语言与年代学 → 残缺古希腊铭文能否同时补字和断代？

Ithaca，缺文复原准确率62%，地域归属71%

按铭文留出，另看断代误差。人工遮字与真实残损分开

[来源](<https://deepmind.google/blog/predicting-the-past-with-ithaca/>)

<a id="b080"></a>

### B080　文博 · 已有评测　序列识别 → 历史手稿能否自动转成可检索文字？

Bentham R0，ICDAR 2014手写识别竞赛材料

字符错误率、校对分钟数。按书写者拆分

[来源](<https://tc11.cvc.uab.es/datasets/HTR%20Competition%202014_1/task_1_1>)

<a id="b081"></a>

### B081　文博 · 相邻研究　盲源分离 → 双面木板画的X射线能否分离正反面？

根特祭坛画研究，双面绘画的混合X射线图像

重叠区残留与专家核查。真实分层图未必存在

[来源](<https://www.ucl.ac.uk/news/2019/aug/ai-uncovers-new-details-about-old-master-paintings>)

<a id="b082"></a>

### B082　预测 · 已有评测　时间序列迁移 → 不同频率和行业能共用一套预测器吗？

Monash Time Series Forecasting Archive，统一多数据集基线

尺度化误差、每序列耗时。各集权重需明确

[来源](<https://arxiv.org/abs/2105.06643>)

<a id="b083"></a>

### B083　航空 · 相邻研究　排队论 → 航班落地后还要滑行多久？

NASA DIP提供跑道使用、滑入和滑出预测服务说明，数据访问另核

分钟MAE与高峰尾误差。固定预报时点

[来源](<https://www.nasa.gov/directorates/armd/aosp/atm-x/dip/dip-services/>)

<a id="b084"></a>

### B084　轨道 · 数据可用　延误传播 → 列车晚点会如何传递到换乘站？

瑞士公共交通实时与预测数据平台，需留存历史快照

同提前量的到站误差。最后更新值不能回填早期

[来源](<https://opentransportdata.swiss/en/cookbook/realtime-prediction-cookbook/>)

<a id="b085"></a>

### B085　港口 · 已有评测　离散优化 → 怎样预倒箱才能减少取箱时的搬移？

集装箱预整理问题，启发式算法与实例研究

搬移次数、相对下界和求解时间。场桥约束单列

[来源](<https://www.sciencedirect.com/science/article/pii/S0957417412002151>)

<a id="b086"></a>

### B086　物流 · 已有评测　组合优化 → 车队容量固定时能否减少配送里程？

Uchoa等CVRP X系列，100个标准实例

相对已知最好解差距、耗时。仅比同一取整规则

[来源](<https://www.sciencedirect.com/science/article/pii/S0377221716306270>)

<a id="b087"></a>

### B087　物流 · 已有评测　三维装箱 → 货物大小混杂时怎样减少空箱容积？

PackingSolver收录三族集装箱装载基准

空间利用率、时间。核对旋转、承重和卸货顺序

[来源](<https://packingsolver3d.readthedocs.io/en/latest/benchmarks/datasets/index.html>)

<a id="b088"></a>

### B088　医疗 · 数据可用　随机调度 → 手术时长不定时如何减少手术室加班？

德国手术室基准衍生病例组合与手术时长分布

加班、等待和取消率。模拟排班收益需另验

[来源](<https://research.utwente.nl/en/publications/leveraging-the-potential-of-the-german-operating-room-benchmarkin/>)

<a id="b089"></a>

### B089　航空 · 已有评测　约束优化 → 保持机翼厚度和升力能减多少阻力？

NASA气动外形优化基准，翼型与三维翼任务

阻力计数、CFD调用量。和只预测升阻力的任务区分

[来源](<https://www.nas.nasa.gov/publications/software/docs/cart3d/pages/publications/AIAA-2015-1719_final.pdf#page=1>)

<a id="b090"></a>

### B090　航空 · 数据可用　退化建模 → 不同飞行剖面下发动机寿命能否外推？

N-CMAPSS，以真实飞行条件驱动仿真生成失效轨迹

按发动机拆分RMSE与晚报惩罚。失效轨迹为仿真

[来源](<https://ntrs.nasa.gov/citations/20205001125>)

<a id="b091"></a>

### B091　航天 · 数据可用　多变量变化检测 → 航天器遥测中哪些异常需要复核？

NASA SMAP和MSL遥测异常数据的公开镜像

事件召回、每天告警数。点调整评分会夸大表现

[来源](<https://huggingface.co/datasets/appleparan/telemanom>)

<a id="b092"></a>

### B092　航天 · 已有评测　轨道不确定性 → 能提前判断哪些交会事件会升级吗？

ESA Kelvins Collision Avoidance，连续交会数据消息

高风险事件召回和风险分数误差。最终估计非实际碰撞

[来源](<https://kelvins.esa.int/collision-avoidance-challenge/data/>)

<a id="b093"></a>

### B093　航天 · 相邻研究　光度反演 → 亮度曲线能否辨别空间碎片翻滚姿态？

CZ-4C光度实验和姿态反演案例

姿态角误差、等价姿态歧义。实验室与在轨分开

[来源](<https://www.sciencedirect.com/science/article/abs/pii/S0273117724003375>)

<a id="b094"></a>

### B094　天文 · 已有评测　不规则采样 → 稀疏多色光变能分辨哪类暂现源吗？

PLAsTiCC，模拟巡天光变分类任务

类别加权对数损失、早期分类延迟。仿真到实测另验

[来源](<https://plasticc.org/>)

<a id="b095"></a>

### B095　天文 · 已有评测　磁场时序 → 磁图能否提前提示太阳耀斑？

SWAN-SF-V2，多变量时序预报基准

真技巧统计量、强耀斑召回。按活动区和时间留出

[来源](<https://arxiv.org/abs/2610.04591>)

<a id="b096"></a>

### B096　天文 · 数据可用　稀有信号筛查 → 候选脉冲星里哪些值得望远镜复测？

HTRU2，17898个候选，其中1639正例

固定复核预算下的召回。多数类准确率会误导

[来源](<https://archive.ics.uci.edu/dataset/372/htru2>)

<a id="b097"></a>

### B097　天文 · 数据可用　宇宙学代理模型 → 能否分离宇宙参数与反馈模型的影响？

CAMELS原始论文4233次宇宙学仿真

跨仿真器参数偏差和区间覆盖。共享初始条件需分组

[来源](<https://arxiv.org/abs/2010.00619>)

<a id="b098"></a>

### B098　天文 · 已有评测　相关测时 → 引力透镜多像间的光变延迟能测多准？

Strong Lens Time Delay Challenge，模拟多像光变

延迟偏差、精度与成功返回率。只报成功样本会偏高

[来源](<https://arxiv.org/abs/1310.4830>)

<a id="b099"></a>

### B099　天文 · 数据可用　瞬态聚类 → 同源重复快速射电暴能否从爆发特征中辨别？

CHIME/FRB第一目录，536次爆发、600行数据

按源留出召回。子爆发和独立事件不可混计

[来源](<https://chime-frb.ca/catalogs/catalog1>)

<a id="b100"></a>

### B100　天文 · 已有评测　散斑抑制 → 恒星强光下能发现多暗的行星？

Exoplanet Imaging Data Challenge，直接成像检测任务

固定假阳性下对比度曲线。注入源与真实源分开

[来源](<https://exoplanet-imaging-challenge.github.io/>)

<a id="b101"></a>

### B101　天文 · 相邻研究　异常检测 → 射电干扰能否去除且保留罕见天体信号？

基于未污染辐射训练的RFI识别研究

干扰召回、真实天体误删率。标注空白不保证无信号

[来源](<https://academic.oup.com/mnras/article/516/4/5367/6692884>)

<a id="b102"></a>

### B102　医疗 · 数据可用　流体仿真 → 低分辨率血流MRI能否恢复血管流量？

4DFlowNet，流量绝对相对误差在体模0.6%–5.8%、健康志愿者1.1%–3.8%

患者外部验证、流量误差。小样本不代表病变血管

[来源](<https://arxiv.org/abs/2004.07035>)

<a id="b103"></a>

### B103　风电 · 相邻研究　流体尾流 → 能否预测下游每台风机的入流损失？

风机尾流实验研究，与全场控制收益分别评测

按风向和稳定度的功率误差。避免湍流时段混洗

[来源](<https://wes.copernicus.org/articles/6/737/2021/index.html>)

<a id="b104"></a>

### B104　数学 · 数据可用　湍流统计 → 稀疏观测能重建多少小尺度流场？

Johns Hopkins Turbulence Database，高分辨率直接数值模拟

能谱、耗散率误差和推理时间。切片不可当独立流场

[来源](<https://turbulence.pha.jhu.edu/datasets.aspx>)

<a id="b105"></a>

### B105　机械 · 已有评测　弹性力学 → 任意几何边界下哪里应力最高？

Geo-FNO Elasticity复现说明，2000例、每例972个不规则点

峰值应力和位置误差。平均误差会掩盖极值

[来源](<https://github.com/leesihun/CAE_ML_Suite/blob/main/dataset/benchmarks/elasticity/README.md>)

<a id="b106"></a>

### B106　材料 · 已有评测　吸附计算 → 哪些多孔材料能从湿空气中选择性捕集二氧化碳？

ODAC23，金属有机框架吸附结构与能量任务

能量误差、前K项精算命中。需另验湿度与循环稳定性

[来源](<https://github.com/Open-Catalyst-Project/odac-data>)

<a id="b107"></a>

### B107　材料 · 数据可用　量子化学 → 从小分子结构能否估计多种电子性质？

QM9，约13.4万种小分子的计算属性

分属性MAE与外推误差。计算标签不等于实验值

[来源](<https://www.tensorflow.org/datasets/catalog/qm9?authuser=117>)

<a id="b108"></a>

### B108　材料 · 数据可用　成分统计 → 只知道化学组成能估计超导临界温度吗？

UCI Superconductivity，21263条材料记录

按材料家族留出温度MAE。重复配方和相结构需区分

[来源](<https://archive.ics.uci.edu/dataset/464/superconductivty%2Bdat>)

<a id="b109"></a>

### B109　光伏 · 数据可用　文献挖掘 → 能否从材料和工艺记录预测钙钛矿器件表现？

Perovskite Database原始论文汇集逾42000件器件

按论文留出效率误差。稳定性记录的覆盖范围另核

[来源](<https://www.nature.com/articles/s41560-021-00941-3>)

<a id="b110"></a>

### B110　制造 · 已有评测　热力耦合 → 金属增材制造后会残留多大应变与翘曲？

NIST AM-Bench 2022，残余应变、应力和变形测量

测点应变误差、释放后变形。打印条件需匹配

[来源](<https://www.nist.gov/ambench>)　[补查1](<https://www.nist.gov/ambench/am-bench-2022-challenge-problems-and-measurement-results>)

<a id="b111"></a>

### B111　芯片 · 已有评测　电路优化 → 能否自动选出满足多项规格的模拟电路尺寸？

AutoCkt报告原理图仿真中至少96.3%测试目标达标

仿真调用次数、版图后达标率。不能解释为晶圆良率

[来源](<https://arxiv.org/abs/2001.01808>)

<a id="b112"></a>

### B112　芯片 · 数据可用　对照成像 → PCB参考图与实拍图能定位哪类缺陷？

DeepPCB，1500对参考图与测试图

按板型留出检测精度、节拍。配准误差会产生假缺陷

[来源](<https://github.com/tangsanli5201/DeepPCB>)

<a id="b113"></a>

### B113　芯片 · 已有评测　图搜索 → 布线拥挤时能否减少芯片设计规则违规？

ISPD 2018初始详细布线竞赛

违规数、线长、过孔和运行时间。统一验证器

[来源](<https://www.ispd.cc/contests/18/index.htm>)

<a id="b114"></a>

### B114　软件 · 已有评测　回归测试 → 能否自动修复真实仓库中的已知软件问题？

SWE-bench Verified，500条筛选任务。另见维护方对评测有效性的讨论

固定成本解决率。公开补丁污染和测试覆盖需核查

[来源](<https://www.swebench.com/>)　[补查1](<https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/>)

<a id="b115"></a>

### B115　软件 · 已有评测　查询优化 → 多表数据库查询怎样避免超慢连接顺序？

JOB，IMDb上113条查询，每条3至16个连接

端到端时间、最慢查询和计划开销。冷热缓存分开

[来源](<https://blog.acolyer.org/2017/01/30/how-good-are-query-optimizers-really/>)

<a id="b116"></a>

### B116　通信 · 已有评测　率失真优化 → 相同带宽下怎样保留更多视觉细节？

CLIC学习式压缩竞赛，按年份和赛道比较

比特率、质量和解码时间。主观和客观指标分开

[来源](<https://archive.compression.cc/2024/tasks/>)

<a id="b117"></a>

### B117　通信 · 数据可用　波传播 → 稀疏导频能否推断无线信道变化？

DeepMIMO信道预测任务及场景

未见区域归一化误差、导频开销。仿真到实测另验

[来源](<https://www.deepmimo.net/docs/applications/1_channel_prediction.html>)

<a id="b118"></a>

### B118　定位 · 数据可用　无线指纹 → 仅凭现有Wi-Fi能否辨别建筑与楼层？

UJIIndoorLoc，3栋多层建筑

楼层命中率、距离中位与尾误差。按设备和日期分组

[来源](<https://www.archive.ics.uci.edu/dataset/310/ujiindoorloc>)

<a id="b119"></a>

### B119　机器人 · 数据可用　触觉振动 → 物体滑落前能否从指尖察觉微滑？

Bristol仿生触觉传感器滑移数据

检测延迟、未见物体召回。固定夹具与自由抓取分开

[来源](<https://data.bristol.ac.uk/data/dataset/1fbyzhdft4rhp2iyptqfbf2mp4>)　[补查1](<https://arxiv.org/abs/2303.00935>)

<a id="b120"></a>

### B120　机器人 · 已有评测　可变形物体力学 → 布料揉皱后能否由机器人铺平？

SoftGym，布料等可变形物体控制环境

覆盖率、动作次数、真机成功率。完整状态与视觉输入分开

[来源](<https://proceedings.mlr.press/v155/lin21a.html>)

<a id="b121"></a>

### B121　物流 · 已有评测　多智能体规划 → 仓库机器人会车怎样避免相互堵塞？

Moving AI多智能体路径规划，含仓库地图和场景

成功率、总路径代价、求解时间。离线规划与持续订单分开

[来源](<https://www.movingai.com/benchmarks/mapf.html>)

<a id="b122"></a>

### B122　法律 · 已有评测　规则推理 → 法规适用条件变化时模型会否误用类比？

LegalBench，6类推理162项任务

逐任务准确率、跨法域误差。题库得分不等于执业可靠性

[来源](<https://arxiv.org/abs/2308.11462>)

<a id="b123"></a>

### B123　法律 · 数据可用　信息抽取 → 长合同里哪些条款需要人工复核？

CUAD，510份合同、41类条款、逾13000标注

固定召回下的待阅段落数。合同模板需去重

[来源](<https://www.atticusprojectai.org/cuad/>)

<a id="b124"></a>

### B124　财务 · 已有评测　数值推理 → 财报问答能否给出可复算的数值依据？

FinQA，财务文本、表格与计算程序

执行准确率、证据召回。相同数值可能来自错误算式

[来源](<https://arxiv.org/abs/2109.00122>)

<a id="b125"></a>

### B125　科研 · 已有评测　图表解析 → 能否从图中读出数值并比较趋势？

ChartQA，约9600个人写问题与23100个自动生成问题

按图表来源拆分，人工题与生成题分报

[来源](<https://arxiv.org/abs/2203.10244>)

<a id="b126"></a>

### B126　文档 · 数据可用　版面分析 → 复杂PDF中能否分离正文、表格和脚注？

DocLayNet，80863页多来源文档

逐类检测精度、阅读顺序误差。后者另需标签

[来源](<https://github.com/DS4SD/DocLayNet>)

<a id="b127"></a>

### B127　文博 · 相邻研究　历史语言学 → 残损泥板的转写能否支持古代语言翻译？

TabletCraft阿卡德语翻译与楔形文字渲染研究

按泥板留出，专家语义一致性。字符渲染与释读分开

[来源](<https://arxiv.org/abs/2608.02609>)

<a id="b128"></a>

### B128　声学 · 已有评测　源分离 → 混合录音中不同声部能分离到什么程度？

MUSDB18测试集上的主观听评研究

信号失真比、听评差异。歌曲级拆分

[来源](<https://arxiv.org/abs/2507.06917>)

<a id="b129"></a>

### B129　体育 · 已有评测　多目标跟踪 → 球员交错时如何保持身份连续？

SportsMOT，240段视频、超过15万帧

身份交换、HOTA。按比赛拆分

[来源](<https://arxiv.org/abs/2304.05170>)

<a id="b130"></a>

### B130　体育 · 已有评测　时序定位 → 整场足球视频中能否标出关键事件时刻？

SoccerNet原版500场完整比赛

不同容忍秒数下的平均精度。回放需去重

[来源](<https://arxiv.org/abs/1804.04527>)

<a id="b131"></a>

### B131　服装 · 数据可用　几何逆设计 → 从三维衣形能否恢复可缝制的二维裁片？

GarmentCodeData，115000个样本，含多种款式

缝合后形状误差、缝线匹配。等价裁片未必唯一

[来源](<https://arxiv.org/abs/2405.17609>)

<a id="b132"></a>

### B132　设计 · 数据可用　空间布局 → 房间能否自动生成无碰撞的家具摆位？

3D-FRONT，带家具的室内场景与语义

碰撞率、通道净宽、人工采用率。布局相似不保证可用

[来源](<https://arxiv.org/abs/2011.09127>)

<a id="b133"></a>

### B133　建筑 · 数据可用　图约束 → 给定房屋边界和邻接需求能否生成户型图？

Graph2Plan使用约8万张标注户型

邻接满足率、面积误差。另核当地建筑规范

[来源](<https://arxiv.org/abs/2004.13204>)

<a id="b134"></a>

### B134　交通 · 已有评测　时空外推 → 未见城市能否预测短时路网流量？

Traffic4cast 2021，10城、2年数据

跨城市速度和流量误差。区分无观测与零流量

[来源](<https://arxiv.org/abs/2203.17070>)

<a id="b135"></a>

### B135　经济 · 相邻研究　空间统计 → 遥感指标能否补足调查间隔期的区域贫困地图？

贫困制图数据与模型综述，需匹配调查地区和年份

区域误差与置信区间。资产指数不等于收入

[来源](<https://arxiv.org/abs/2607.29457>)

<a id="b136"></a>

### B136　灾害 · 数据可用　多模态分流 → 灾后图片与短文本能否帮助筛出救援信息？

CrisisMMD，多场灾害的图文与人道类别标签

跨事件召回、重复消息率。发帖量不代表需求总量

[来源](<https://arxiv.org/abs/1805.00713>)

<a id="b137"></a>

### B137　数学 · 已有评测　图形推理 → 几何问题的答案是否真正依赖图示？

GeoChallenge约9万道自动生成多选题

全选正确率及移除图像后的变化。选择题不等于证明

[来源](<https://arxiv.org/abs/2603.19252>)

<a id="b138"></a>

### B138　数学 · 已有评测　符号回归 → 能否由数据恢复简洁的物理公式？

SRBench相关研究，252个回归问题

精确公式恢复率、复杂度、运行时间。等价表达需归并

[来源](<https://arxiv.org/abs/2107.14351>)

<a id="b139"></a>

### B139　数学 · 相邻研究　极值组合 → 能否搜索到更大的无三点共线集合？

FunSearch的cap set构造案例，按维数查历史下界

同维集合大小、独立验算时间。构造下界不等于最优

[来源](<https://deepmind.google/blog/funsearch-making-new-discoveries-in-mathematical-sciences-using-large-language-models/>)

<a id="b140"></a>

### B140　数学 · 已有评测　组合构造 → 能否生成满足禁子图约束的图？

RamseyGadgets构图任务

独立验证通过率、顶点数与预算。区分已有构造和新纪录

[来源](<https://arxiv.org/abs/2608.14999>)

<a id="b141"></a>

### B141　数学 · 已有评测　算法选择 → 同类布尔可满足性实例该用哪个求解器？

SATzilla求解器组合与竞赛研究

含特征计算的限时解题数、惩罚运行时间

[来源](<https://arxiv.org/abs/1111.2249>)

<a id="b142"></a>

### B142　数学 · 相邻研究　方程发现 → 稀疏含噪时空观测中能识别控制方程吗？

Weak-PDE-LEARN，噪声和观测稀缺下的方程识别

项集合恢复率、系数偏差。外推轨迹另评

[来源](<https://arxiv.org/abs/2309.04699>)

<a id="b143"></a>

### B143　天文 · 数据可用　星系形态 → 人工巡天分类能否扩展到更暗的星系？

Galaxy Zoo DECaLS，约31.4万星系形态研究

分亮度校准误差、罕见形态召回。人类投票有分歧

[来源](<https://arxiv.org/abs/2102.08414>)

<a id="b144"></a>

### B144　物理 · 已有评测　轨迹重建 → 密集碰撞事件中哪些探测点来自同一粒子？

TrackML粒子径迹挑战，准确性赛道

加权径迹得分、每事件运行时间。模拟与真实探测器分开

[来源](<https://arxiv.org/abs/1904.06778>)

<a id="b145"></a>

### B145　物理 · 已有评测　粒子集合分类 → 高能喷注能否区分不同粒子来源？

Particle Transformer与JetClass基准

固定信号效率的背景拒绝率。跨生成器验证

[来源](<https://arxiv.org/abs/2202.03772>)

<a id="b146"></a>

### B146　材料 · 相邻研究　逆向设计 → 双材料晶格能否实现指定热膨胀和刚度？

热弹性点阵超材料逆设计研究

热膨胀系数与刚度偏差、可制造率。需独立力学复核

[来源](<https://arxiv.org/abs/2602.20173>)

<a id="b147"></a>

### B147　建筑 · 数据可用　计算流体 → 建筑群布局会让哪些街角出现强风？

UrbanFlow-3K，3000组格子玻尔兹曼仿真

街道峰值风速误差、单布局时间。真实街区外部验证

[来源](<https://arxiv.org/abs/2603.16554>)

<a id="b148"></a>

### B148　环境 · 相邻研究　空间插值 → 少量站点能否补全城市细颗粒物分布？

北京PM2.5即时估计研究

未见站点浓度误差、高污染日召回。插值与未来预报分开

[来源](<https://arxiv.org/abs/2607.07279>)

<a id="b149"></a>

### B149　环境 · 已有评测　地表动态 → 天气异常后植被和地表影像如何变化？

EarthNet2021卫星影像序列预测挑战

植被指数和时空误差。云掩模会改变可评样本

[来源](<https://arxiv.org/abs/2104.10066>)

<a id="b150"></a>

### B150　建筑 · 数据可用　能源基线 → 节能改造后能否量化真实节电量？

Building Data Genome 2，1636栋非住宅建筑、3053块能源表

未改造时的负荷误差。改造因果收益还需对照

[来源](<https://arxiv.org/abs/2006.02273>)

<a id="b151"></a>

### B151　环境 · 数据可用　实例分割 → 街景中哪些废弃物需要分拣？

TACO原始论文1500幅图、4784个标注

按材质召回、跨地点表现。可见件数不等于重量

[来源](<https://arxiv.org/abs/2003.06975>)

<a id="b152"></a>

### B152　水文 · 相邻研究　地下水动力学 → 哪些地区的地下水位会进入低位区间？

地下水分类预警研究，气候和水文地理变量

分流域提前月数和误报。分类与米级水位预测分开

[来源](<https://arxiv.org/abs/2506.22461>)

<a id="b153"></a>

### B153　材料 · 已有评测　材料信息学 → 成分和晶体结构分别能预测哪些性质？

Matbench原版13个任务，约312至13.2万样本

按任务交叉验证误差。与稳定相筛选的Discovery分开

[来源](<https://arxiv.org/abs/2005.00707>)

<a id="b154"></a>

### B154　材料 · 数据可用　多任务学习 → 玻璃配方能否同时预估光学和热学性质？

GlassNet覆盖85项玻璃性质

跨配方家族分项误差。缺测不作为零值

[来源](<https://arxiv.org/abs/2303.15538>)

<a id="b155"></a>

### B155　材料 · 已有评测　高分子信息学 → 聚合物重复单元能否预测宏观性质？

PolyBench26预印本，近25万条属性记录、8种性质

按骨架拆分的误差。分子量、制备条件和标签来源需核对

[来源](<https://arxiv.org/abs/2609.27036>)

<a id="b156"></a>

### B156　成像 · 数据可用　多视几何 → 从少量视角能否恢复新视角下的外观？

RTMV近2000个光线追迹场景

图像质量、渲染帧率与显存。合成与实拍分开

[来源](<https://arxiv.org/abs/2205.07058>)

<a id="b157"></a>

### B157　成像 · 已有评测　三维重建 → 室内扫描能否自动恢复带语义的空间模型？

ScanNet，1513个场景、约250万视图

三维交并比、几何误差。不同视角不等于独立房间

[来源](<https://arxiv.org/abs/1702.04405>)

<a id="b158"></a>

### B158　机器人 · 已有评测　动力学控制 → 机械臂能否操纵未见过的对象？

ManiSkill2，多类刚体和软体操作任务

未见物体成功率与交互次数。仿真结果单列

[来源](<https://arxiv.org/abs/2302.04659>)

<a id="b159"></a>

### B159　机器人 · 相邻研究　竞速决策 → 小型赛车能否在弯道安全完成超车？

F1TENTH实车超越研究

超车成功、碰撞与圈速。固定对手策略需说明

[来源](<https://arxiv.org/abs/2510.26040>)

<a id="b160"></a>

### B160　渔业 · 相邻研究　轨迹分类 → 只有船舶定位轨迹能辨别渔船类型吗？

AIS轨迹渔船分类研究

未见船舶宏F1。船型分类不等于判断正在捕捞

[来源](<https://arxiv.org/abs/2501.02038>)

<a id="b161"></a>

### B161　定位 · 相邻研究　水声导航 → 失去卫星信号后多台水下机器人能否互相定位？

被动声学协同定位与因子图研究

位置漂移、通信负担。水池与开放水域分开

[来源](<https://arxiv.org/abs/2506.14690>)

<a id="b162"></a>

### B162　包装 · 生产案例　工艺推荐 → 老旧设备换产品时能否一次调到合格？

WEF的ACG Shirwal案例，5000多种SKU，一次通过率相对提高37%，质量调机时间减少43%

按SKU的首批合格率、调机分钟数。未给出原始分母

[来源](<https://reports.weforum.org/docs/WEF_Global_Lighthouse_Network_2026.pdf?trk=article-ssr-frontend-pulse_little-text-block#page=10>)

<a id="b163"></a>

### B163　面板 · 生产案例　过程控制 → 显示面板生产能否减少良率损失？

群创高雄八厂，WEF报告过程能力提高40%、良率损失减少33%

同产品缺陷分布与良率百分点。损失下降不能直接换算为良率上涨

[来源](<https://www.weforum.org/media/lighthouses-boost-sustainability-with-fourth-industrial-revolution-transformation>)

<a id="b164"></a>

### B164　冲压 · 生产案例　成形力学 → 薄板成形能否随材料变化实时降低废料？

WEF工厂案例，冲压成形材料成本节省12.5%

每合格件材料成本、报废重量。需要消除材料单价波动

[来源](<https://www.weforum.org/stories/artificial-intelligence/ai-transforming-factory-floor-artificial-intelligence>)

<a id="b165"></a>

### B165　冲压 · 生产案例　连接力学 → 板厚波动时能否预防无铆钉连接失败？

WEF案例，决策树辅助压铆，缺陷率降低66%

每万连接点缺陷、拉脱强度。非整车良率

[来源](<https://www.weforum.org/stories/artificial-intelligence/ai-transforming-factory-floor-artificial-intelligence>)

<a id="b166"></a>

### B166　制药 · 生产案例　过程统计 → 工艺转移时能否降低批次收率波动？

罗氏巴塞尔案例，收率波动下降60%、技术转移时间减半

收率方差、转移周期。平均收率提升幅度未知

[来源](<https://initiatives.weforum.org/global-lighthouse-network/case-study-details/roche---basel/aJYTG0000000LUH4A2>)

<a id="b167"></a>

### B167　物流 · 生产案例　供需匹配 → 工厂直达消费者能否缩短交付周期？

联合利华合肥案例，31项数字化应用，交付周期缩短75%、运营成本降低24%

订单至交付时长、单件成本。多项改造难以拆分

[来源](<https://initiatives.weforum.org/global-lighthouse-network/case-study-details/unilever-hefei-supply-chain-resilience/aJYTG00000018YD4AY>)

<a id="b168"></a>

### B168　数学 · 已有评测　辅助线搜索 → 能否自动完成奥赛几何证明？

IMO-30上AlphaGeometry报告25题，HAGeo预印本报告28题

同题集证明通过率、时间和外部工具预算。协议需对齐

[来源](<https://deepmind.google/blog/alphageometry-an-olympiad-level-ai-system-for-geometry/>)　[补查1](<https://arxiv.org/abs/2512.00097>)

<a id="b169"></a>

### B169　风电 · 已有评测　时空预测 → 机组间位置和状态能否提高整场风电预报？

KDD Cup 2022 SDWPF，134台风机、约半年记录

场站与逐机RMSE。限电和缺失值需单列

[来源](<https://arxiv.org/abs/2208.04360>)

<a id="b170"></a>

### B170　硬件 · 已有评测　神经形态计算 → 事件驱动网络在何种负载下更省电？

NeuroBench算法与系统评测框架

相同精度下每次推理能耗、延迟、内存。计入外部处理

[来源](<https://arxiv.org/abs/2304.04640>)

<a id="b171"></a>

### B171　道路 · 已有评测　路面检测 → 跨国家和车型能否识别坑洞与裂缝？

RDD2022，6国47420张道路图像

跨国F1、每公里误报。区别于平整度测量

[来源](<https://arxiv.org/abs/2209.08538>)

<a id="b172"></a>

### B172　光学 · 相邻研究　多精度仿真 → 光子器件能否减少高精度仿真次数？

MAPS多精度器件数据和光子逆设计设施

全波调用次数、制造扰动下的性能损失。仅低精度得分不足

[来源](<https://arxiv.org/abs/2503.01046>)

<a id="b173"></a>

### B173　制造 · 相邻研究　多传感诊断 → 能否不用摄像头识别打印喷嘴堵塞？

FDM打印声学、温度和振动融合研究

故障检出延迟、跨打印机召回。与自动纠偏分开

[来源](<https://arxiv.org/abs/2602.16108>)


## 初选问题

<a id="a01"></a>

### A01　材料 · 仿真　量子化学 → 催化剂表面最低能吸附构型能否更快找到？

AdsorbML论文一档配置，命中率87.36%，计算提速约2000倍

建议指标 · 固定命中率下的密度泛函计算次数

[来源](<https://arxiv.org/abs/2211.16486>)　[补查1](<https://github.com/Open-Catalyst-Project/AdsorbML>)

<a id="a02"></a>

### A02　材料 · 离线　热力学凸包 → 能否从大量假想晶体中筛出稳定候选？

Matbench Discovery，按相对凸包能量判稳定性，提供统一测试标签

建议指标 · 稳定相F1、每百次精算确认数、实验合成率

[来源](<https://arxiv.org/abs/2308.14920>)

<a id="a03"></a>

### A03　材料 · 仿真　分子动力学 → 能否绕开每一步昂贵的量子力计算？

MD17与修订版rMD17，按分子和训练集规模分开比较

建议指标 · 力与能量MAE、长轨迹能量漂移

[来源](<https://iopscience.iop.org/article/10.1088/2632-2153/ad8f13>)

<a id="a04"></a>

### A04　城建 · 离线　计算几何 → 卫星影像能否直接转成独立建筑轮廓？

SpaceNet 2获奖代码，按建筑实例的交并比阈值匹配

建议指标 · 建筑级F1、每平方公里人工修图时间

[来源](<https://medium.com/the-downlinq/2nd-spacenet-competition-winners-code-release-c7473eea7c11>)

<a id="a05"></a>

### A05　地学 · 离线　地震波形分析 → 换到陌生台网还能准确拾取P波和S波吗？

SeisBench跨数据集比较，含预训练模型

建议指标 · 到时误差、事件漏检率、每台站日误报

[来源](<https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2021JB023499>)

<a id="a06"></a>

### A06　地学 · 仿真　全波形反演 → 能否从地震记录快速恢复地下速度结构？

OpenFWI，12套合成数据共2.1TB

建议指标 · 跨地质构造MAE、结构相似度、单次反演用时

[来源](<https://arxiv.org/abs/2111.02926>)　[补查1](<https://openfwi-lanl.github.io/docs/benchmark.html>)

<a id="a07"></a>

### A07　服装 · 仿真　布料动力学 → 换体型、面料和姿势后能否即时预测衣服垂坠？

CLOTH3D，多服装、体型和动作序列的三维仿真数据

建议指标 · 顶点误差、穿模比例、每帧耗时

[来源](<https://arxiv.org/abs/1912.02792>)

<a id="a08"></a>

### A08　光学 · 实验　天文自适应光学 → 显微镜能否实时纠正样本引起的像差？

相位差法波前感知约100毫秒，变形镜校准提速超过100倍，传统物理基线

建议指标 · 残余波前误差、每秒校正次数

[来源](<https://pubmed.ncbi.nlm.nih.gov/38168170/>)

<a id="a09"></a>

### A09　光学 · 仿真　电磁逆设计 → 多波长超透镜能否兼顾最差波长的聚焦效率？

二维算例，三波长最低效率从40.0%升至65.2%，对比对称化参考设计

建议指标 · 加工偏差下的最低效率、全波求解次数

[来源](<https://www.nature.com/articles/s41598-026-78977-2>)

<a id="a10"></a>

### A10　光学 · 仿真　光线追迹 → 多片镜头能否从零生成可用初始设计？

DeepLens课程学习，复合镜头从头优化

建议指标 · 全视场光斑半径、传递函数、公差良率

[来源](<https://arxiv.org/abs/2302.01089>)

<a id="a11"></a>

### A11　海洋 · 离线　海洋环流建模 → 能否低成本生成海流和温盐多日预报？

XiHe预印本报告10天预报推理0.35秒，未计资料同化

建议指标 · 按深度的温盐误差、流速误差、全流程时间

[来源](<https://arxiv.org/abs/2402.02995>)

<a id="a12"></a>

### A12　海洋 · 现场　多源遥感 → 公开定位记录遗漏了多少工业渔船活动？

Nature卫星制图研究，检测到的渔船约75%未出现在公共AIS监测中，属于观测发现

建议指标 · 匹配召回、误识别、单位海域复核成本

[来源](<https://www.nature.com/articles/s41586-023-06825-8>)　[补查1](<https://globalfishingwatch.org/article/the-next-frontier-of-ocean-governance-ai-satellites-and-transparency/>)

<a id="a13"></a>

### A13　海运 · 仿真　气象航线优化 → 在到港时间约束下怎样降低油耗？

论文算例报告SFC下降3.35%–9.73%，需另验全航次节油量

建议指标 · 每吨海里油耗、延误、恶劣海况暴露

[来源](<https://www.sciencedirect.com/science/article/pii/S002980182503714X>)

<a id="a14"></a>

### A14　航空 · 现场　大气物理 → 航班能否低成本避开易形成凝结尾迹的区域？

Google与美国航空早期70次试飞，尾迹减少54%。后续2400次跨大西洋航班试验中，成功执行避让的子组比对照少形成62%尾迹

建议指标 · 额外燃油、持久尾迹长度、净气候效应

[来源](<https://blog.google/innovation-and-ai/models-and-research/google-research/contrail-avoidance-research/>)

<a id="a15"></a>

### A15　航空 · 仿真　流体力学 → 从翼型几何能否直接估计不同攻角下的升阻力？

AirfRANS，1000组二维稳态CFD，含外推任务

建议指标 · 升阻力误差、设计排序、求解时间

[来源](<https://www.ml-for-physical-simulation-challenge.irt-systemx.fr/airfoil-challenge-neurips2024/dataset/>)

<a id="a16"></a>

### A16　航天 · 现场　结构优化 → 能否在相同载荷与安装约束下减轻航天支架？

NASA Goddard生成式设计案例，比较人工与算法设计的应力集中

建议指标 · 同安全系数下的质量、设计至交付天数

[来源](<https://www.nasa.gov/technology/goddard-tech/nasa-turns-to-ai-to-design-mission-hardware/>)

<a id="a17"></a>

### A17　环境 · 离线　高光谱反演 → 卫星能否在下传前识别甲烷羽流？

EMIT正射校正前后影像，UnorthoDOS公开评估

建议指标 · 羽流交并比、每轨误报、下传量与功耗

[来源](<https://arxiv.org/abs/2609.04906>)

<a id="a18"></a>

### A18　机器人 · 数据　三维几何 → 面对未见过的杂乱物体，机械臂该抓哪里？

GraspNet，88个物体、97280张图、超过11亿个抓取姿态

建议指标 · 未见物体平均精度、真机每小时成功抓取数

[来源](<https://graspnet.net/>)

<a id="a19"></a>

### A19　机器人 · 现场　飞行动力学 → 高速飞行时能否靠机载感知实时选择轨迹？

Swift与3位顶级飞手比赛，25场赢15场

建议指标 · 完赛率、圈速、换场地后的表现

[来源](<https://www.ifi.uzh.ch/en/news-archive/2023/drone-race.html>)　[补查1](<https://www.nature.com/articles/s41586-023-06419-4>)

<a id="a20"></a>

### A20　机械 · 数据　流体力学 → 能否在设计阶段筛掉高风阻车身？

DrivAerNet++，8000种车身，数据生成约300万CPU小时

建议指标 · 未见车型阻力系数误差、单次评估时间

[来源](<https://arxiv.org/abs/2406.09624>)　[补查1](<https://proceedings.neurips.cc/paper_files/paper/2024/hash/013cf29a9e68e4411d0593040a8a1eb3-Abstract.html>)

<a id="a21"></a>

### A21　机械 · 仿真　有限元拓扑优化 → 载荷或固定点改变后能否立即生成轻量结构？

OAT预印本，OpenTO含220万结构，报告单GPU推理不到1秒

建议指标 · 同材料用量的柔度、不可行率、复核耗时

[来源](<https://arxiv.org/abs/2510.23667>)

<a id="a22"></a>

### A22　交通 · 现场　交通流优化 → 只调整信号灯配时能否减少停车和排放？

Google Green Light早期试点，停车最多减30%，路口排放估计最多减10%

建议指标 · 全路网延误、每车排放、行人等待

[来源](<https://blog.google/innovation-and-ai/models-and-research/google-research/green-light-traffic-reduction/>)

<a id="a23"></a>

### A23　交通 · 仿真　多智能体调度 → 多列火车冲突时怎样减少连锁延误？

Flatland铁路调度挑战，含列车故障及拥堵场景

建议指标 · 到达率、总延误、重新排程时间

[来源](<https://arxiv.org/abs/2012.05893>)　[补查1](<https://www.aicrowd.com/challenges/flatland>)

<a id="a24"></a>

### A24　交通 · 数据　概率轨迹预测 → 复杂路口多车多行人未来会如何互动？

Waymo Open Motion，103354段20秒场景，常用预测窗口8秒

建议指标 · 最小平均位移误差、漏预测率、碰撞率

[来源](<https://waymo.com/intl/fil/open/data/motion/>)

<a id="a25"></a>

### A25　科研 · 离线　证据检索 → 能否自动找到支持或反驳科学主张的原文？

SciFact，给出判断并定位摘要证据句，提供代码与标注

建议指标 · 证据与标签联合F1、人工核查时间

[来源](<https://arxiv.org/abs/2004.14974>)

<a id="a26"></a>

### A26　零售 · 离线　层级预测 → 门店到全国的销量预测如何保持一致？

M5，42840条层级时间序列，采用加权均方根尺度误差WRMSSE

建议指标 · WRMSSE、缺货率、库存周转

[来源](<https://arxiv.org/pdf/2103.08250#page=8>)

<a id="a27"></a>

### A27　能源 · 实验　等离子体动力学 → 换一台聚变装置还能提前预警破裂吗？

DIII-D和JET，缓解措施需要约30毫秒提前量，数据受限

建议指标 · 固定误报率下的召回、有效预警时间

[来源](<https://www.nature.com/articles/s41586-019-1116-4>)　[补查1](<https://w3.pppl.gov/~ethier/WM_Tang/Nature.568.526.full.pdf#page=3>)

<a id="a28"></a>

### A28　能源 · 离线　退化动力学 → 能否提前淘汰短寿命电芯？

Severson等，用前100次循环预测寿命，测试误差9.1%

建议指标 · 跨批次误差、节约测试天数

[来源](<https://www.nature.com/articles/s41560-019-0356-8>)　[补查1](<https://web.mit.edu/braatzgroup/Severson_NatureEnergy_2019.pdf#page=2>)

<a id="a29"></a>

### A29　能源 · 现场　尾流物理 → 上游风机能否让整个风场多发电？

多月对照，全风速发电增益1.2%±0.4%，6–8米/秒时3.0%±0.7%，物理模型基线

建议指标 · 全年净发电量、疲劳载荷

[来源](<https://www.nature.com/articles/s41560-022-01085-8>)　[补查1](<https://static1.squarespace.com/static/55885cf4e4b04e6344662d6a/t/62f52158a9b9221b6a663b2b/1660232027111/ho_etal_natureenergy2022.pdf#page=2>)

<a id="a30"></a>

### A30　能源 · 实验　贝叶斯优化 → 如何少做长周期测试就筛出耐用的快充协议？

224种候选，16天完成筛选，无早期预测的穷举估算超过500天

建议指标 · 同等寿命目标下的测试天数、电芯消耗

[来源](<https://www.nature.com/articles/s41586-020-1994-5>)

<a id="a31"></a>

### A31　能源 · 仿真　最优控制 → 社区储能如何同时削峰、降电费和减排？

CityLearn 2022，17户社区数字孪生，对照为无电池控制

建议指标 · 峰值、电费、排放、循环损耗

[来源](<https://www.citylearn.net/dev/citylearn_challenge/2022.html>)

<a id="a32"></a>

### A32　能源 · 离线　概率预测 → 光伏出力的不确定性怎样传给调度系统？

GEFCom2014太阳能概率预测赛道

建议指标 · 分位数损失、区间覆盖率、备用电力成本

[来源](<https://robjhyndman.com/papers/gefcom2014.pdf#page=13>)

<a id="a33"></a>

### A33　能源 · 实验　等离子体控制 → 能否实时维持多种聚变等离子体形状？

TCV实机实验，19个磁线圈联合控制

建议指标 · 边界误差、稳定持续时间、控制延迟

[来源](<https://deepmind.google/blog/accelerating-fusion-science-through-learned-plasma-control/>)

<a id="a34"></a>

### A34　能源 · 现场　热力学控制 → 数据中心怎样随热负荷变化降低冷却用电？

DeepMind早期报告冷却用电最多下降40%，口径限冷却子系统

建议指标 · 同负载同气候的冷却千瓦时、总能效

[来源](<https://deepmind.google/blog/deepmind-ai-reduces-google-data-centre-cooling-bill-by-40/>)　[补查1](<https://deepmind.google/blog/safety-first-ai-for-autonomous-data-centre-cooling-and-industrial-control/>)

<a id="a35"></a>

### A35　能源 · 仿真　图优化 → 线路过载时如何避免级联停电？

PowRL在L2RPN多个竞赛环境上评测

建议指标 · 稳定运行步数、断电损失、调度动作次数

[来源](<https://arxiv.org/abs/2212.02397>)

<a id="a36"></a>

### A36　农业 · 数据　遥感时间序列 → 能否在收获前预测各地大豆单产？

SustainBench，2005–2016年美国857、阿根廷135、巴西32个县级区域

建议指标 · 跨年份与跨国误差，吨/公顷

[来源](<https://sustainlab-group.github.io/sustainbench/docs/datasets/sdg2/crop_yield.html>)

<a id="a37"></a>

### A37　农业 · 仿真　作物生长模型 → 天气不确定时怎样少施氮肥并稳产？

CropGym，PCSE作物仿真环境，可按日交互

建议指标 · 单位面积净收益、氮盈余、歉收风险

[来源](<https://cropgym.ai/>)

<a id="a38"></a>

### A38　气象 · 离线　球面图网络 → 能否低成本反复计算全球中期预报？

GraphCast，单台TPU v4不到1分钟生成10天预报，1380个评测项中超过90%优于HRES

建议指标 · 同初始化条件下的误差、极端事件召回

[来源](<https://deepmind.google/blog/graphcast-ai-model-for-faster-and-more-accurate-global-weather-forecasting/>)

<a id="a39"></a>

### A39　气象 · 离线　水文迁移学习 → 无测站流域能否提前预警洪水？

Nature全球评估，部分极端洪水提前5天的可靠性与GloFAS当天相当

建议指标 · 按重现期分层的命中率、误报率

[来源](<https://www.nature.com/articles/s41586-024-07145-1>)　[补查1](<https://research.google/pubs/ai-increases-global-access-to-reliable-flood-forecasts-2/>)

<a id="a40"></a>

### A40　气象 · 离线　雷达回波外推 → 局地暴雨未来90分钟落在哪里？

DGMR，气象人员在89%的比较案例中首选该方法，属于偏好评价

建议指标 · 强降水临界成功指数、预警提前量

[来源](<https://deepmind.google/blog/nowcasting-the-next-hour-of-rain/>)

<a id="a41"></a>

### A41　软件 · 现场　组合优化 → 怎样减少算力集群中无法使用的零散资源？

AlphaEvolve调度策略上线超过一年，平均释放Google全球算力的0.7%

建议指标 · 同等服务水平下的资源利用率、排队尾延迟

[来源](<https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/>)

<a id="a42"></a>

### A42　软件 · 现场　指令搜索 → 通用排序库的短序列分支还能缩短吗？

AlphaDev，短序列最高提速70%，超过25万元素的序列约1.7%

建议指标 · 不同处理器上的耗时、代码体积

[来源](<https://deepmind.google/blog/alphadev-discovers-faster-sorting-algorithms/>)

<a id="a43"></a>

### A43　软件 · 离线　编译优化 → 怎样少做反复编译就选出更小的机器码？

Meta LLM Compiler，LLVM编译选项调优任务

建议指标 · 相较标准优化的代码字节数、编译次数

[来源](<https://ai.meta.com/research/publications/meta-large-language-model-compiler-foundation-models-of-compiler-optimization/>)

<a id="a44"></a>

### A44　设计 · 仿真　振动模态分析 → 小提琴面板外形改变后共振频率如何变化？

A Data-Driven Approach to Violin Making，从几何参数预测面板模态频率

建议指标 · 逐阶频率误差、实物敲击验证偏差

[来源](<https://arxiv.org/abs/2102.04254>)

<a id="a45"></a>

### A45　生命科学 · 离线　三维几何 → 单条蛋白质序列能否推断实验结构？

AlphaFold在CASP14全部靶标GDT中位数92.4，历史盲测

建议指标 · 结构精度、低置信区域占比、每例耗时

[来源](<https://deepmind.google/blog/alphafold-a-solution-to-a-50-year-old-grand-challenge-in-biology/>)

<a id="a46"></a>

### A46　生态 · 离线　声景分离 → 多物种重叠鸣叫时能否同时清点物种？

BirdCLEF 2026参赛论文，60秒环境录音，234种鸟类、两栖类及昆虫

建议指标 · 长尾物种召回、跨地点误报率

[来源](<https://ceur-ws.org/Vol-4283/paper335.pdf#page=1>)

<a id="a47"></a>

### A47　声学 · 仿真　近场声全息 → 少量麦克风能否重建振动表面的声场？

PINN-SFD预印本，物理约束自监督重建

建议指标 · 不同采样密度下的声压误差、重建秒数

[来源](<https://arxiv.org/abs/2505.00897>)

<a id="a48"></a>

### A48　数学 · 离线　整数规划 → 求解器能否更早给出高质量可行解和最优界？

NeurIPS ML4CO 2021，考查求解器决策策略

建议指标 · 固定时限内的最优间隙、原始与对偶积分

[来源](<https://www.ecole.ai/2021/ml4co-competition/>)　[补查1](<https://proceedings.mlr.press/v176/gasse22a/gasse22a.pdf#page=1>)

<a id="a49"></a>

### A49　数学 · 实验　张量分解 → 针对特定硬件能否发现更快的矩阵乘法？

AlphaTensor，特定大矩阵在V100和TPU v2上比常用算法快10%–20%

建议指标 · 同精度下的吞吐量、误差、峰值显存

[来源](<https://deepmind.google/blog/discovering-novel-algorithms-with-alphatensor/>)

<a id="a50"></a>

### A50　数学 · 离线　形式证明搜索 → 竞赛数学题能否自动生成可核验证明？

miniF2F原版488条形式命题，含验证和测试两部分

建议指标 · 固定时间与采样次数的证明内核检查通过率

[来源](<https://arxiv.org/abs/2109.00110>)

<a id="a51"></a>

### A51　数学 · 仿真　偏微分方程 → 不同边界条件下能否用代理模型替代反复数值求解？

PDEBench，多方程、初始条件和参数的数值数据

建议指标 · 归一化误差、守恒偏差、长期滚动稳定性

[来源](<https://arxiv.org/abs/2210.07182>)

<a id="a52"></a>

### A52　数学 · 离线　定理检索 → 在大型数学库中哪些引理能完成当前证明？

LeanDojo原始基准从数学库抽取98734条定理与证明

建议指标 · 未见前提下的证明成功率、检索次数

[来源](<https://arxiv.org/abs/2306.15626>)

<a id="a53"></a>

### A53　数学 · 离线　低维拓扑 → 能否从几何数据发现纽结代数不变量之间的新关系？

Nature数学发现案例，已有几何与代数联系，缺少统一发现榜单

建议指标 · 未见纽结预测误差、经证明的新命题数

[来源](<https://www.nature.com/articles/s41586-021-04086-x>)

<a id="a54"></a>

### A54　水务 · 仿真　管网水力学 → 稀疏传感器能否同时找出缓慢和突发漏水？

BattLeDIM 2020后续论文，平均经济评分422660欧元，召回95.6%，为模拟计分

建议指标 · 定位距离、发现延迟、误派工成本。与F02原赛区分评测协议和训练信息

[来源](<https://www.sciencedirect.com/science/article/pii/S0043135426002204>)　[补查1](<https://battledim.ucy.ac.cy/?page_id=270>)

<a id="a55"></a>

### A55　水务 · 数据　多标签识别 → 下水道巡检视频中哪些缺陷需要优先维修？

Sewer-ML，9年75618段视频、约130万帧，原始基线加权F2为55.11%，正常类F1为90.94%

建议指标 · 按经济影响加权的F2、无缺陷F1、复核时长

[来源](<https://vap.aau.dk/sewer-ml/>)　[补查1](<https://arxiv.org/abs/2103.10895>)

<a id="a56"></a>

### A56　天文 · 仿真　弱信号检测 → 能否从非平稳噪声中更快筛出双黑洞并合？

MLGWSC-1，逐级增加噪声真实性和信号复杂度，与传统搜索比较

建议指标 · 固定误报频率下的灵敏距离、处理实时率

[来源](<https://arxiv.org/abs/2209.11146>)

<a id="a57"></a>

### A57　天文 · 仿真　射电成像 → 能否分离拥挤天区里相互重叠的射电源？

SKA Science Data Challenge 1，模拟天图与源表匹配

建议指标 · 完备率、可靠度、通量偏差

[来源](<https://academic.oup.com/mnras/article/500/3/3821/5918002>)　[补查1](<https://arxiv.org/pdf/2009.13346#page=3>)

<a id="a58"></a>

### A58　天文 · 离线　凌星信号分类 → 海量周期性变暗中哪些来自行星？

NASA ExoMiner为开普勒任务新增验证301颗行星，属验证数量

建议指标 · 固定误报下的召回率、人工复核量

[来源](<https://www.nasa.gov/missions/kepler/new-deep-learning-method-adds-301-planets-to-keplers-total-count/>)

<a id="a59"></a>

### A59　天文 · 数据　引力透镜成像 → 怎样从巡天图像中甄别罕见引力弧？

Space Warps与Euclid Q1，人机协作筛选并用候选重训

建议指标 · 每千张候选的确认数、注入模拟源召回

[来源](<https://blog.spacewarps.org/>)

<a id="a60"></a>

### A60　文博 · 现场　遥感几何识别 → 从大片荒漠影像中能否找出微弱人工地画？

纳斯卡调查，AI筛选配合6个月田野调查，新发现303幅具象地画

建议指标 · 每百候选确认数、单位调查人日发现数

[来源](<https://pubmed.ncbi.nlm.nih.gov/39312651/>)

<a id="a61"></a>

### A61　文博 · 实验　断层成像 → 能否在不展开碳化纸卷的情况下读出墨迹？

Vesuvius Challenge，首卷解读和墨迹检测赛题

建议指标 · 墨迹分割F分数、专家确认可读字符数

[来源](<https://vesuviuschallenge.org/firstscroll>)　[补查1](<https://www.kaggle.com/competitions/vesuvius-challenge-ink-detection/overview>)

<a id="a62"></a>

### A62　物流 · 离线　逆向优化 → 配送顺序怎样更贴近熟练司机的实际路线？

Amazon末端配送挑战论文，本地1107条路线平均分0.0367，越低越好

建议指标 · 路线差异、实车耗时与准时率

[来源](<https://www.cirrelt.ca/documentstravail/cirrelt-2021-30.pdf#page=2>)

<a id="a63"></a>

### A63　芯片 · 离线　波动光学 → 能否快速预测曝光后图形并减少掩模修正次数？

LithoBench，RTX 3090 上 LithoGAN 0.013秒/图，DAMO 0.030秒/图，前向仿真

建议指标 · 同等边缘误差下的耗时、掩模写入次数、实测良率

[来源](<https://papers.nips.cc/paper_files/paper/2023/file/604b9fa9e1c16284e6517d923cf9ff20-Paper-Datasets_and_Benchmarks.pdf#page=7>)

<a id="a64"></a>

### A64　芯片 · 现场　统计过程控制 → 复杂芯片换工艺时能否更快定位良率损失？

联电台南厂报告良率达到97%，设计套件交付时间缩短57%，多项改造并行，未披露原良率

建议指标 · 分产品良率变化百分点、根因定位工时

[来源](<https://initiatives.weforum.org/navigating-global-value-chain-disruption/case-study-details/united-microelectronics-corporation---tainan/aJYTG0000000tKf4AI>)

<a id="a65"></a>

### A65　芯片 · 离线　图布局 → 芯片宏单元布局能否在一天内提出可用候选？

Nature 2021作者报告生成布局少于6小时，训练成本另计。独立评估讨论了复现差异

建议指标 · 布线后时序、功耗、面积、拥塞和总工时

[来源](<https://www.nature.com/articles/s41586-021-03544-w>)　[补查1](<https://arxiv.org/abs/2302.11014>)

<a id="a66"></a>

### A66　医疗 · 临床　傅里叶逆问题 → 少采样膝关节MRI能否保留细微病灶？

fastMRI，108名患者配对阅片，标准与加速图像比较

建议指标 · 同等诊断一致性下的检查分钟数、漏诊率

[来源](<https://nyulangone.org/news/new-research-finds-fastmri-scans-generated-artificial-intelligence-are-accurate-traditional-mri>)

<a id="a67"></a>

### A67　医疗 · 离线　逆规划 → 能否在放疗计划前预测三维剂量分布？

OpenKBP，340例头颈癌，冠军剂量分数2.429、DVH分数1.478，均越低越好

建议指标 · 可执行计划达标率、人工修改时间

[来源](<https://pubmed.ncbi.nlm.nih.gov/34156719/>)

<a id="a68"></a>

### A68　医疗 · 离线　阵列信号处理 → 超声能否用更少发射角度保持图像分辨率？

PICMUS平面波成像挑战，统一波束形成网格

建议指标 · 轴向和横向分辨率、对比度、帧率

[来源](<https://www.creatis.insa-lyon.fr/Challenge/IEEE_IUS_2016/node/35>)　[补查1](<https://backend.orbit.dtu.dk/ws/portalfiles/portal/127276288/07728908.pdf#page=2>)

<a id="a69"></a>

### A69　医疗 · 离线　统计重建 → 低剂量CT能否保留低对比度肝病灶？

AAPM Low Dose CT挑战，四分之一剂量任务，20例测试

建议指标 · 病灶检出率、假阳性、重建时间

[来源](<https://www.aapm.org/grandchallenge/lowdoseCT/>)

<a id="a70"></a>

### A70　医疗 · 临床　风险分层 → 乳腺筛查能否减少双人阅片负担？

MASAI随机试验早期分析，阅片工作量下降44.3%

建议指标 · 每千人检出、间期癌、召回与阅片量

[来源](<https://pubmed.ncbi.nlm.nih.gov/37541274/>)　[补查1](<https://pubmed.ncbi.nlm.nih.gov/39904652/>)

<a id="a71"></a>

### A71　医疗 · 临床　实时视觉 → 结肠镜检查中能否提示容易漏掉的腺瘤？

意大利3中心随机试验，685人，主要终点为至少发现1个腺瘤的患者比例

建议指标 · 腺瘤检出率、非肿瘤切除率、检查时长

[来源](<https://pubmed.ncbi.nlm.nih.gov/32371116/>)

<a id="a72"></a>

### A72　医疗 · 离线　数字病理 → 全切片淋巴结扫描中能否找到微小转移灶？

CAMELYON16，优胜算法切片级AUC 0.994，病灶定位另评

建议指标 · 固定每片误报数的病灶召回、阅片时间

[来源](<https://geertlitjens.nl/publication/ehte-17/ehte-17.pdf#page=5>)

<a id="a73"></a>

### A73　医疗 · 实验　天文自适应光学 → 眼球像差能否实时补偿以看清视网膜细胞？

DMD集成自适应光学眼底镜，多模态成像可行性研究

建议指标 · 视场、细胞分辨能力、每眼成像时间

[来源](<https://pubmed.ncbi.nlm.nih.gov/37450750/>)

<a id="a74"></a>

### A74　医疗 · 离线　天文源提取 → 识别遥远星系的算法能否给乳腺肿瘤染色评分？

剑桥约2000例，阳性与阴性分类和人工一致率最高96%，历史图像处理基线

建议指标 · 跨医院一致率、每千片复核工时

[来源](<https://www.cruk.cam.ac.uk/publications/astronomical-algorithms-for-automated-analysis-of-tissue-protein-expression-in-breast-cancer/>)　[补查1](<https://www.cruk.cam.ac.uk/news/cancer-researchers-and-astronomers-team-up-to-beat-cancer/>)

<a id="a75"></a>

### A75　灾害 · 离线　火场传播 → 能否从遥感和天气数据预判明天的过火范围？

Next Day Wildfire Spread，神经网络曲线下面积28.4%，随机森林22.5%，精确率–召回率口径

建议指标 · 跨年份召回、误报面积

[来源](<https://scispace.com/pdf/next-day-wildfire-spread-a-machine-learning-dataset-to-2xeghkfn.pdf#page=5>)

<a id="a76"></a>

### A76　制造 · 数据　表面纹理分析 → 轧钢线上能否定位细小表面缺陷？

NEU-DET，1800张200×200图像，6类钢材缺陷

建议指标 · 固定漏检率下的误剔率、每秒检测面积

[来源](<https://www.mdpi.com/2076-3417/14/21/9836>)

<a id="a77"></a>

### A77　制造 · 离线　声学异常检测 → 机器换环境后能否仅凭声音识别异常？

DCASE 2023 Task 2，区分源域与目标域，提供基线和评测脚本

建议指标 · 目标域AUC、低误报区间pAUC

[来源](<https://dcase.community/challenge2023/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring>)　[补查1](<https://dcase.community/documents/challenge2023/technical_reports/DCASE2023_Gou_65_t2.pdf#page=3>)

<a id="a78"></a>

### A78　制造 · 实验　闭环控制 → 挤出式3D打印能否在废件形成前纠偏？

剑桥团队，超过100万张喷嘴沉积图像及打印参数，含纠错实验

建议指标 · 每百件报废数、材料损失、纠偏延迟

[来源](<https://www.nature.com/articles/s41467-022-31985-y>)

<a id="a79"></a>

### A79　制造 · 仿真　退化建模 → 涡扇发动机还能工作多少个循环？

NASA C-MAPSS FD001的开源复现实验，核对寿命标签截断方式

建议指标 · 剩余寿命RMSE、晚报惩罚、提前停机损失

[来源](<https://github.com/IEEE-IES-Industrial-AI-Lab/Industrial-Predictive-Maintenance>)

<a id="a80"></a>

### A80　制造 · 仿真　多变量过程监控 → 传感器一起漂移时能否及早识别工艺故障？

Tennessee Eastman所引版本，41个测量变量和11个操纵变量

建议指标 · 固定误报下的检测延迟、跨工况准确率

[来源](<https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0349385>)

<a id="a81"></a>

### A81　制造 · 数据　计算几何 → 异形板材裁切怎样减少边角废料？

ESICUP公开装箱与切割实例集，传统优化基线

建议指标 · 同批零件的材料利用率、切割长度、求解秒数

[来源](<https://github.com/ESICUP/datasets>)

<a id="a82"></a>

### A82　制造 · 离线　离散优化 → 多工件多机床加工顺序怎样缩短总工期？

Taillard作业车间实例，公开已知上下界

建议指标 · 固定求解时限下的最大完工时间、与下界差距

[来源](<https://www.optimizizer.com/TA.php>)

<a id="a83"></a>

### A83　制造 · 离线　无监督异常定位 → 极小缺陷、反光和照明变化下能否稳定质检？

MVTec AD 2，8个场景超8000张图，发布论文所测方法平均AU-PRO低于60%

建议指标 · 缺陷区域定位、每万件漏检、误剔与节拍

[来源](<https://arxiv.org/abs/2503.21622>)　[补查1](<https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2>)
