# 呼叫中心回拨爽约补窗

回拨服务按历史漏接率分派，联系许可与约定时段冲突时转人工。 工作台面向客服班组排班员，处理预约回拨单和安排二次回拨。

```sh
docker compose up --build -d
docker compose exec -T app pytest -q
```

工作台 `http://localhost:18203`。按分区筛选，点选记录可展开四项实测、修订链和模型的局部响应。重算容量后导出对账 CSV，签发回执留存在本地数据卷。接口说明位于 `/docs`。

```sh
docker compose exec -T app python -m callbackbench.cli evidence
docker compose exec -T app python -m callbackbench.cli compare --capacity 0
docker compose down
```

[使用手册](docs/OPERATIONS.md) · [字段和算法](docs/SPEC.md) · [模块和陷阱](docs/DEPTH.md)
