"""Synthetic bilingual anchors, no participant transcripts."""

pairs = [
    (
        "I still enjoy gardening on weekends.",
        "现在每到周末我还是很喜欢种花。",
        "I rarely feel like gardening anymore. I stopped doing my other hobbies too.",
        "我现在很少有心思种花了，其他爱好也都放下了。",
    ),
    (
        "I've been in a good mood most days.",
        "我最近大部分时间心情不错。",
        "I wake up sad almost every morning and it lasts all day.",
        "我几乎每天早晨醒来都很难过，一整天都缓不过来。",
    ),
    (
        "My sleep has been regular and restful.",
        "我最近作息规律，睡得很踏实。",
        "Most nights I wake up at three and cannot fall back asleep.",
        "最近多数晚上我三点就醒了，之后怎么也睡不着。",
    ),
    (
        "I have enough energy to get my chores done.",
        "我的精力足够做完家务。",
        "I feel exhausted every day. I often have to sit down halfway through the dishes.",
        "我每天都很累，洗碗洗到一半经常得坐下来歇着。",
    ),
    (
        "I eat about as much as usual.",
        "我最近饭量跟平常差不多。",
        "For weeks I have had almost no appetite and have been skipping meals.",
        "我已经连续几个星期没什么胃口，经常不吃饭。",
    ),
    (
        "I am comfortable with how I have handled things.",
        "我觉得自己最近处理事情还行。",
        "I keep blaming myself every day for letting everyone down.",
        "我每天不停地责怪自己，觉得让大家失望了。",
    ),
    (
        "Reading has been easy for me lately.",
        "我最近看书挺轻松的。",
        "I lose track of the story almost every time I read. I keep rereading each page.",
        "我现在几乎每次看书都走神，每一页都要来回读。",
    ),
    (
        "I move and talk at my usual pace.",
        "我最近说话和做事的速度都很正常。",
        "My family keeps telling me that I move and speak much more slowly lately.",
        "家人最近总说我动作和说话都明显慢了。",
    ),
]


def anchors():
    a = []
    for i in range(24):
        seq = [pairs[(i + j * 3) % 8] for j in range(4)]
        a.append(
            tuple(
                [" ".join(q[lang + 2 * int(j <= i // 8)] for j, q in enumerate(seq))]
                for lang in [0, 1]
            )
        )
    return a
