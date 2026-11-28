# 深度登记 · AI/ML

## 功能模块

| 模块 ID | 职责 | 算法与约束 | 核心实现 | 独立测试 |
| --- | --- | --- | --- | --- |
| M1 | callback_order · 单据规范校验、同版冲突隔离和来源对账 | 预约回拨单 | `src/callbackbench/callback_order/service.py` | `tests/test_callback_order.py` |
| M2 | consent_wave · 按收件与标签成熟时点分别回放三套时间窗 | 预约回拨单 | `src/callbackbench/consent_wave/service.py` | `tests/test_consent_wave.py` |
| M3 | reach_signals · 按工艺派生指标、锁定训练窗口尺度和异常边界 | 预约回拨单 | `src/callbackbench/reach_signals/service.py` | `tests/test_reach_signals.py` |
| M4 | miss_bayes · 训练主模型、逐单推断并留存可追溯参数 | 预约回拨单 | `src/callbackbench/miss_bayes/service.py` | `tests/test_miss_bayes.py` |
| M5 | slot_calibration · 使用独立校准与留出窗，报告区间覆盖和历史基线；按留出窗逐辖区决定换版 | 预约回拨单 | `src/callbackbench/slot_calibration/service.py`、`src/callbackbench/slot_calibration/release.py` | `tests/test_slot_calibration.py`、`tests/test_calibration_release.py` |
| M6 | team_mix · 按历史分桶和工位构成报告分布变化 | 预约回拨单 | `src/callbackbench/team_mix/service.py` | `tests/test_team_mix.py` |
| M7 | callback_slots · 按多条状态约束和可用容量形成处置单 | 预约回拨单 | `src/callbackbench/callback_slots/service.py` | `tests/test_callback_slots.py` |
| M8 | contact_log · 原子签发、并发拦截和 CSV 守恒导出 | 预约回拨单 | `src/callbackbench/contact_log/service.py` | `tests/test_contact_log.py` |

## 陷阱登记

| TRAP | 输入情况 | 设计 | 实现 | 测试锚点 |
| --- | --- | --- | --- | --- |
| TRAP-14 | 同修订版本冲突 | 显式边界验证与可定位回执 | `src/callbackbench/callback_order/service.py` | `tests/test_callback_order.py::test_revision_collision_quarantines_both` |
| TRAP-19 | 异常证据优先于容量条件 | 显式边界验证与可定位回执 | `src/callbackbench/callback_slots/service.py` | `tests/test_callback_slots.py::test_rule_order_is_explicit_when_failures_overlap` |
| TRAP-23 | 迟到记录只有收件后才可见 | 显式边界验证与可定位回执 | `src/callbackbench/consent_wave/service.py` | `tests/test_consent_wave.py::test_event_and_receipt_must_both_be_visible` |
| TRAP-24 | 分配总量与剩余容量守恒 | 显式边界验证与可定位回执 | `src/callbackbench/callback_slots/service.py` | `tests/test_callback_slots.py::test_default_reservation_reconciles` |
| TRAP-32 | 恒定观测列稳健缩放 | 显式边界验证与可定位回执 | `src/callbackbench/reach_signals/service.py` | `tests/test_reach_signals.py::test_zero_spread_is_well_defined` |
| TRAP-42 | 未来修订隔离 | 显式边界验证与可定位回执 | `src/callbackbench/consent_wave/service.py` | `tests/test_consent_wave.py::test_future_correction_cannot_reach_training` |
| TRAP-43 | 空正例平均精确率 | 显式边界验证与可定位回执 | `src/callbackbench/slot_calibration/service.py` | `tests/test_slot_calibration.py::test_class_prior_never_explodes` |
| TRAP-44 | 分布外警戒转人工 | 显式边界验证与可定位回执 | `src/callbackbench/reach_signals/service.py` | `tests/test_reach_signals.py::test_ood_can_veto_a_high_point_forecast` |
| TRAP-53 | 逐笔与批量推断一致 | 显式边界验证与可定位回执 | `src/callbackbench/miss_bayes/service.py` | `tests/test_miss_bayes.py::test_batch_and_singleton_agree` |
| TRAP-54 | 上游变化更新预览指纹 | 显式边界验证与可定位回执 | `src/callbackbench/contact_log/service.py` | `tests/test_contact_log.py::test_changed_input_rejects_old_preview` |
| TRAP-55 | 留出窗标签泄漏进校准拟合 | 留出样本不参与拟合，只在独立窗比较 | `src/callbackbench/slot_calibration/release.py` | `tests/test_calibration_release.py::test_holdout_labels_never_enter_either_fit` |
| TRAP-56 | 小辖区留出样本太少，换版随几条结果翻转 | 留出下限和配对噪声门槛，不达标沿用共用校准 | `src/callbackbench/slot_calibration/release.py` | `tests/test_calibration_release.py::test_small_holdout_cannot_flip_the_version`、`::test_area_gain_inside_its_own_noise_keeps_incumbent` |
| TRAP-57 | 换版辖区与沿用辖区概率来源混写 | 逐单记录校准版本和口径，排程与回执同一份概率 | `src/callbackbench/callback_slots/rules.py`、`src/callbackbench/workflow.py` | `tests/test_calibration_release.py::test_signed_schedule_and_receipt_share_calibration_probabilities` |
| TRAP-58 | 签发写到一半失败留下半版 | 单事务写入，失败回滚保留上一版 | `src/callbackbench/contact_log/service.py` | `tests/test_calibration_release.py::test_interrupted_issue_keeps_previous_version` |

## 对账与不变量规则

- 回拨坐席分钟 = 已预留量 + 剩余量。
- 预览绑定输入数据、建模结果、校准版本和容量参数。签发凭当前版本比较并返回可回放快照。
- 原始交付数量等于接收笔数和隔离笔数之和。
- 每个辖区要么使用区内校准，要么使用共用校准，二者恰取其一；排程与签发回执引用同一校准版本。
- 校准换版只由留出窗的分区误差与区间覆盖决定，留出样本从不参与拟合。
