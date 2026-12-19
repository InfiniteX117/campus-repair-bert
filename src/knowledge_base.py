"""Domain knowledge base for the campus repair data generator.

76 buildings in 7 groups and 58 facilities in 8 groups (the "other" group is
kept in the knowledge base but has no synthetic training samples, matching the
original report's category distribution).
"""
from __future__ import annotations

BUILDING_GROUPS = {
    "宿舍楼": [
        "1号宿舍楼", "2号宿舍楼", "3号宿舍楼", "4号宿舍楼",
        "5号宿舍楼", "6号宿舍楼", "7号宿舍楼", "8号宿舍楼",
        "9号宿舍楼", "10号宿舍楼", "11号宿舍楼", "12号宿舍楼",
        "东区1号宿舍楼", "东区2号宿舍楼", "西区1号宿舍楼", "西区2号宿舍楼",
    ],
    "教学楼": [
        "第一教学楼", "第二教学楼", "第三教学楼", "第四教学楼", "第五教学楼",
        "第六教学楼", "第七教学楼", "第八教学楼", "第九教学楼", "第十教学楼",
        "综合教学楼", "文科教学楼", "理科教学楼", "工科教学楼", "研究生教学楼",
    ],
    "食堂": [
        "第一食堂", "第二食堂", "第三食堂", "第四食堂", "第五食堂",
        "清真食堂", "教工食堂", "东区食堂", "西区食堂", "风味食堂",
    ],
    "图书馆": [
        "图书馆", "东区图书馆", "西区图书馆", "南区图书馆", "北区图书馆",
    ],
    "实验室": [
        "材料实验室", "物理实验室", "化学实验室", "生物实验室",
        "计算机实验室", "电子实验室", "机械实验室", "土木实验室",
        "环境实验室", "人工智能实验室", "网络实验室", "语音实验室",
    ],
    "行政楼": [
        "行政楼", "办公楼", "教务处楼", "学生事务中心", "后勤服务中心",
        "校医院", "保卫处楼", "财务处楼", "档案馆",
    ],
    "体育场馆": [
        "体育馆", "田径场", "游泳馆", "篮球馆", "羽毛球馆",
        "网球馆", "大礼堂", "学生活动中心", "风雨操场",
    ],
}

BUILDINGS = [b for group in BUILDING_GROUPS.values() for b in group]

FACILITIES = {
    "plumbing": [
        "水龙头", "水管", "马桶", "下水道", "淋浴器",
        "热水器", "洗手池", "地漏", "角阀", "冲水阀",
    ],
    "electrical": [
        "灯管", "灯泡", "插座", "开关", "电闸",
        "配电箱", "路灯", "电表", "电线",
    ],
    "carpentry": [
        "门锁", "门把手", "窗户", "课桌", "椅子",
        "床板", "衣柜", "天花板", "书架",
    ],
    "hvac": [
        "空调", "空调外机", "暖气片", "排气扇",
        "中央空调", "地暖", "新风系统",
    ],
    "network": [
        "路由器", "交换机", "网口", "WiFi", "校园网",
        "网线", "无线AP",
    ],
    "cleaning": [
        "垃圾桶", "地面卫生", "卫生间", "垃圾堆放点", "走廊卫生",
    ],
    "elevator": [
        "电梯", "电梯门", "电梯按钮",
    ],
    "other": [
        "墙面", "玻璃门", "消防栓", "饮水机",
        "投影仪", "监控摄像头", "雨棚", "护栏",
    ],
}

# Templates: category -> list of (pattern, severity, allowed_facilities or None).
# Every pattern contains both {loc} and {fac}.
TEMPLATES = {
    "plumbing": [
        ("{loc}的{fac}爆裂了，水漫出来了", "urgent", None),
        ("{loc}的{fac}漏水很严重，已经流到走廊了", "urgent", None),
        ("{loc}的{fac}堵了，污水都溢出来了", "urgent", ["下水道", "马桶", "地漏", "洗手池"]),
        ("{loc}的{fac}漏水严重，请马上派人处理", "urgent", None),
        ("{loc}的{fac}突然喷水了", "urgent", None),
        ("{loc}的{fac}一直在漏水", "normal", None),
        ("{loc}的{fac}坏了，无法正常使用", "normal", None),
        ("{loc}的{fac}堵塞了", "normal", None),
        ("{loc}的{fac}不出水了", "normal", None),
        ("{loc}的{fac}有异响", "normal", None),
        ("{loc}的{fac}关不紧了", "normal", None),
        ("报修：{loc}的{fac}需要维修", "normal", None),
        ("{loc}的{fac}有点松动", "low", None),
        ("{loc}的{fac}水流有点小，不急", "low", ["水龙头", "水管", "淋浴器", "洗手池"]),
    ],
    "electrical": [
        ("{loc}的{fac}冒烟了，好像要着火", "urgent", None),
        ("{loc}的{fac}有焦糊味", "urgent", None),
        ("{loc}的{fac}漏电了", "urgent", ["插座", "电线", "开关", "配电箱", "电闸"]),
        ("{loc}的{fac}突然断电了，跳闸了", "urgent", ["电闸", "配电箱", "插座", "电表"]),
        ("停电了，{loc}的{fac}没电", "urgent", None),
        ("{loc}的{fac}不亮了", "normal", ["灯管", "灯泡", "路灯"]),
        ("{loc}的{fac}坏了", "normal", None),
        ("{loc}的{fac}一闪一闪的", "normal", ["灯管", "灯泡", "路灯"]),
        ("{loc}的{fac}没有电", "normal", None),
        ("{loc}的{fac}开关失灵", "normal", ["开关", "配电箱", "电闸"]),
        ("{loc}的{fac}有点暗", "low", ["灯管", "灯泡", "路灯"]),
        ("{loc}的{fac}偶尔接触不良", "low", ["插座", "开关", "电线", "电表"]),
        ("{loc}的{fac}外壳有点松动", "low", ["插座", "开关", "配电箱"]),
    ],
    "carpentry": [
        ("{loc}的{fac}坏了，钥匙打不开", "urgent", ["门锁", "门把手"]),
        ("{loc}的{fac}卡住了，人被关在屋里", "urgent", ["门锁", "门把手", "窗户"]),
        ("{loc}的{fac}掉落下来了", "urgent", ["天花板", "窗户", "书架", "衣柜"]),
        ("{loc}的{fac}坏了", "normal", None),
        ("{loc}的{fac}关不上", "normal", ["窗户", "门锁", "衣柜", "门把手"]),
        ("{loc}的{fac}打不开", "normal", ["门锁", "窗户", "衣柜", "门把手"]),
        ("{loc}的{fac}松动了", "normal", ["门锁", "课桌", "椅子", "床板", "书架", "门把手"]),
        ("{loc}的{fac}关不严", "normal", ["衣柜", "窗户"]),
        ("{loc}的{fac}摇晃得厉害", "normal", ["课桌", "椅子", "床板", "书架"]),
        ("{loc}的{fac}有点松动", "low", ["门锁", "椅子", "课桌", "门把手"]),
        ("{loc}的{fac}表面有划痕", "low", ["课桌", "椅子", "衣柜", "书架"]),
        ("{loc}的{fac}有点旧，不影响使用", "low", None),
    ],
    "hvac": [
        ("{loc}的{fac}漏水严重，地面积水了", "urgent", ["空调", "暖气片", "中央空调", "地暖"]),
        ("{loc}的{fac}冒烟了", "urgent", None),
        ("{loc}的{fac}突然掉下来一块", "urgent", ["空调外机", "排气扇"]),
        ("{loc}的{fac}不制冷了", "normal", ["空调", "中央空调"]),
        ("{loc}的{fac}不制热", "normal", ["空调", "暖气片", "中央空调", "地暖"]),
        ("{loc}的{fac}不转了", "normal", ["空调", "空调外机", "排气扇", "新风系统"]),
        ("{loc}的{fac}有异响", "normal", None),
        ("{loc}的{fac}漏水", "normal", ["空调", "暖气片", "中央空调", "地暖"]),
        ("{loc}的{fac}不工作", "normal", None),
        ("{loc}的{fac}风有点小", "low", ["空调", "排气扇", "中央空调", "新风系统"]),
        ("{loc}的{fac}噪音有点大", "low", ["空调", "空调外机", "排气扇", "新风系统"]),
    ],
    "network": [
        ("{loc}的{fac}断了，整个楼层都上不了网", "urgent", ["路由器", "交换机", "网线", "校园网", "无线AP"]),
        ("{loc}的{fac}冒烟了", "urgent", ["路由器", "交换机", "网线"]),
        ("{loc}的{fac}完全无法连接，影响上课", "urgent", ["网口", "校园网", "无线AP", "交换机"]),
        ("{loc}的{fac}连不上网", "normal", ["路由器", "校园网", "网口", "无线AP", "网线"]),
        ("{loc}的{fac}信号很差", "normal", ["WiFi", "无线AP", "路由器", "校园网"]),
        ("{loc}的{fac}无法连接", "normal", ["网口", "WiFi", "无线AP", "路由器"]),
        ("{loc}的{fac}网速很慢", "normal", ["校园网", "WiFi", "路由器", "无线AP"]),
        ("{loc}的{fac}时断时续", "normal", ["校园网", "WiFi", "网口", "网线"]),
        ("{loc}的{fac}坏了", "normal", None),
        ("{loc}的{fac}偶尔卡顿", "low", ["校园网", "WiFi", "路由器"]),
    ],
    "cleaning": [
        ("{loc}的{fac}堵住了，满地都是污水", "urgent", ["卫生间"]),
        ("{loc}的{fac}堆满了，有异味且招虫子", "urgent", ["垃圾桶", "垃圾堆放点"]),
        ("{loc}的{fac}需要清理", "normal", None),
        ("{loc}的{fac}很脏", "normal", None),
        ("{loc}的{fac}有异味", "normal", None),
        ("{loc}的{fac}需要保洁", "normal", None),
        ("{loc}的{fac}有点脏，麻烦打扫一下", "low", None),
    ],
    "elevator": [
        ("{loc}的{fac}困人了，有人被困在里面", "urgent", ["电梯"]),
        ("{loc}的{fac}突然停了", "urgent", ["电梯"]),
        ("{loc}的{fac}打不开", "urgent", ["电梯门"]),
        ("{loc}的{fac}急速下坠", "urgent", ["电梯"]),
        ("{loc}的{fac}有异响", "normal", None),
        ("{loc}的{fac}运行不稳", "normal", ["电梯"]),
        ("{loc}的{fac}上的按钮不灵敏", "normal", ["电梯"]),
        ("{loc}的{fac}故障了", "normal", None),
        ("{loc}的{fac}指示灯有点暗", "low", ["电梯"]),
    ],
}

PREFIXES = ["", "", "", "你好，", "老师您好，", "麻烦看一下，", "报修：", "不好意思打扰了，"]
SUFFIXES = ["", "", "", "，谢谢", "，请尽快处理", "，辛苦了", "，麻烦安排维修人员", "，谢谢老师"]

CN_FLOORS = ["一", "二", "三", "四", "五", "六"]

# Category sample counts, matching Table 3-2 of the original report.
CATEGORY_SAMPLE_COUNTS = {
    "plumbing": 98,
    "electrical": 115,
    "carpentry": 89,
    "hvac": 62,
    "network": 51,
    "cleaning": 32,
    "elevator": 37,
}
