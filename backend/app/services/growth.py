from datetime import date
from uuid import uuid4

from ..catalog import STOCK_IDS
from ..db import many
from ..taxonomy import BRANCH_SECTIONS, topic_tree

ATTRIBUTES = {"theory": "理论洞察", "engineering": "工程实现", "interview": "面试实战"}
# action: attribute, normal award, label, deduplication rule, key prefix, reference type
XP_RULES = {
    "master_entry": (
        "theory",
        25,
        "标记已掌握",
        "每个词条首次",
        "master:entry",
        "entry",
    ),
    "skill_create": (
        "theory",
        70,
        "Skill 收录词条",
        "每个新词条首次",
        "skill:create",
        "entry",
    ),
    "skill_expand": (
        "theory",
        45,
        "扩充已有词条",
        "同词条每日一次",
        "skill:expand",
        "entry",
    ),
    "paper_judgment": (
        "theory",
        35,
        "写下论文判断",
        "每篇首次",
        "paper:judgment",
        "entry",
    ),
    "qa_save": ("theory", 25, "存回问答", "同条目同回答一次", "qa:save", "entry"),
    "practice_ac": (
        "engineering",
        80,
        "练习实测通过",
        "每题首通",
        "practice:ac",
        "practice",
    ),
    "practice_daily": (
        "engineering",
        15,
        "再次实测通过",
        "首通后其他日期每天一次",
        "practice:ac_daily",
        "practice",
    ),
    "practice_review": (
        "engineering",
        20,
        "审阅练习代码",
        "每题每日一次",
        "practice:review",
        "practice",
    ),
    "project_confirm": (
        "engineering",
        60,
        "确认有证据的个人贡献",
        "每个项目首次",
        "project:confirm",
        "entry",
    ),
    "mock_finish": (
        "interview",
        60,
        "完成模拟面试",
        "每场一次，每个有效回答另加 15，上限 150",
        "mock:finish",
        "mock",
    ),
    "real_interview": (
        "interview",
        120,
        "记录真实面试",
        "每场一次，未通过保留经验",
        "real:create",
        "real_interview",
    ),
    "real_question": (
        "interview",
        30,
        "复盘面试真题",
        "每题首次写下改进并完成复盘",
        "real:question",
        "real_interview",
    ),
    "real_passed": (
        "interview",
        50,
        "面试已通过",
        "每场首次通过",
        "real:milestone",
        "real_interview",
    ),
    "real_offer": (
        "interview",
        100,
        "拿到 Offer",
        "每场首次获得",
        "real:milestone",
        "real_interview",
    ),
}


def total_xp_for_step(level):
    return int(round(120 * level**1.35 / 10) * 10)


def attr_xp_for_step(level):
    return int(round(80 * level**1.3 / 10) * 10)


def compute_progress(total_xp, step_fn):
    level, current = 1, total_xp
    while current >= (step := step_fn(level)):
        current -= step
        level += 1
    return dict(
        level=level,
        total_xp=total_xp,
        current_level_xp=current,
        next_level_xp=step,
        progress_percent=round(100 * current / step, 1),
    )


def stage_title(level):
    for limit, name in [
        (2, "起步探索者"),
        (5, "实证践行者"),
        (9, "系统攻坚者"),
        (14, "架构判断者"),
    ]:
        if level <= limit:
            return name
    return "主线构建者"


def award(
    db,
    dedupe_key,
    attribute,
    action,
    amount,
    label,
    ref_type=None,
    ref_id=None,
    *,
    timestamp=None,
):
    if amount <= 0:
        return None
    key = uuid4().hex
    result = db.execute(
        """INSERT INTO xp_events
        (id,dedupe_key,attribute,action,amount,label,ref_type,ref_id,created_at)
        VALUES(?,?,?,?,?,?,?,?,coalesce(?,CURRENT_TIMESTAMP)) ON CONFLICT(dedupe_key) DO NOTHING""",
        (
            key,
            dedupe_key,
            attribute,
            action,
            amount,
            label,
            ref_type,
            ref_id,
            timestamp,
        ),
    )
    if not result.rowcount:
        return None
    total = db.execute("SELECT sum(amount) FROM xp_events").fetchone()[0]
    level = compute_progress(total, total_xp_for_step)["level"]
    return dict(
        id=key,
        attribute=attribute,
        attribute_name=ATTRIBUTES[attribute],
        action=action,
        amount=amount,
        label=label,
        ref_type=ref_type,
        ref_id=ref_id,
        total_xp=total,
        level=level,
        title=stage_title(level),
        leveled_up=level > compute_progress(total - amount, total_xp_for_step)["level"],
    )


def credit(
    db, action, key, *, suffix="", parent=None, amount=None, label=None, timestamp=None
):
    attr, base, name, _, prefix, kind = XP_RULES[action]
    if action in ("skill_expand", "practice_review") and not suffix:
        suffix = date.today().isoformat()
    if action in ("real_passed", "real_offer"):
        suffix = action.removeprefix("real_")
    if not label:
        table, field = {
            "entry": ("entries", "title"),
            "practice": ("practice_problems", "title"),
            "mock": ("interview_sessions", "topic"),
            "real_interview": ("real_interviews", "company"),
        }[kind]
        if action == "real_question":
            table, field = "real_interview_questions", "question_text"
        row = db.execute(f"SELECT {field} FROM {table} WHERE id=?", (key,)).fetchone()
        if row and row[0]:
            label = name + " · " + row[0]
    event = award(
        db,
        ":".join(filter(None, (prefix, key, suffix))),
        attr,
        action,
        base if amount is None else amount,
        label or name,
        kind,
        parent or key,
        timestamp=timestamp,
    )
    return [event] if event else []


def passed_practice(db, key, timestamp=None):
    first = db.execute(
        "SELECT date(created_at,'localtime') FROM xp_events WHERE dedupe_key=?",
        (f"practice:ac:{key}",),
    ).fetchone()
    if not first:
        return credit(db, "practice_ac", key, timestamp=timestamp)
    day = db.execute(
        "SELECT date(coalesce(?,CURRENT_TIMESTAMP),'localtime')", (timestamp,)
    ).fetchone()[0]
    return (
        credit(db, "practice_daily", key, suffix=day, timestamp=timestamp)
        if day > first[0]
        else []
    )


def finished_mock(db, key, timestamp=None):
    answers = db.execute(
        """SELECT count(*) FROM interview_turns WHERE session_id=?
                            AND trim(user_answer)<>'' AND skipped=0""",
        (key,),
    ).fetchone()[0]
    return credit(
        db, "mock_finish", key, amount=min(150, 60 + 15 * answers), timestamp=timestamp
    )


def entry_edit(db, item, fields):
    key = item["id"]
    if (
        item["entry_type"] == "paper"
        and isinstance(fields.get("user_judgment"), str)
        and fields["user_judgment"].strip()
    ):
        return credit(db, "paper_judgment", key)
    if item["entry_type"] == "project" and fields.get("contribution_confirmed") is True:
        if db.execute(
            "SELECT 1 FROM evidence_links WHERE entry_id=? AND evidence_status='verified' AND chunk_id IS NOT NULL",
            (key,),
        ).fetchone():
            return credit(db, "project_confirm", key)
    return []


def backfill(db):
    # Record completion even for a pristine vault, where a legitimate backfill earns zero.
    if db.execute("PRAGMA user_version").fetchone()[0] >= 5:
        return
    if not db.execute("SELECT 1 FROM xp_events LIMIT 1").fetchone():
        for (
            key,
            time,
        ) in db.execute("""SELECT problem_id,created_at FROM practice_submissions
                WHERE json_extract(execution_result_json,'$.passed')=1 ORDER BY created_at,rowid"""):
            passed_practice(db, key, time)
        for key, time in db.execute(
            "SELECT id,created_at FROM interview_sessions WHERE status='finished'"
        ):
            finished_mock(db, key, time)
        for item in many(
            db,
            "SELECT id,entry_type,body_json,created_at,updated_at FROM entries ORDER BY rowid",
        ):
            key, body = item["id"], item["body"]
            if key not in STOCK_IDS and not body.get("candidate_id"):
                credit(
                    db,
                    "skill_create",
                    key,
                    label="历史收录词条",
                    timestamp=item["created_at"],
                )
            judgment = body.get("user_judgment")
            if (
                item["entry_type"] == "paper"
                and isinstance(judgment, str)
                and judgment.strip()
            ):
                credit(db, "paper_judgment", key, timestamp=item["updated_at"])
    db.execute("PRAGMA user_version=5")


def skill_tree(db):
    catalog = many(
        db,
        """SELECT id,title,summary,entry_type,tags_json,json_object(
        'category_id',json_extract(body_json,'$.category_id'),'subtopic_id',json_extract(body_json,'$.subtopic_id'),
        'order',json_extract(body_json,'$.order')) AS body_json FROM entries WHERE entry_type='concept' ORDER BY title""",
    )
    mastered = {
        r[0]
        for r in db.execute("""SELECT entry_id FROM entry_mastery UNION
        SELECT ref_id FROM xp_events WHERE action IN ('skill_create','skill_expand')""")
    }
    active = {
        r[0]
        for r in db.execute("""SELECT anchor_entry_id FROM qa_sessions UNION
        SELECT id FROM entries WHERE json_array_length(body_json,'$.saved_qa')>0""")
    }
    branches = []
    for branch in topic_tree(catalog):
        if branch["id"] not in BRANCH_SECTIONS:
            continue
        sections = branch["sections"]
        placed = {e["id"] for group in sections for e in group["entries"]}
        others = [e for e in branch["entries"] if e["id"] not in placed]
        if others:
            sections.append(dict(id="other", title="其他词条", entries=others))
        for section in sections:
            section["nodes"] = [
                dict(
                    id=e["id"],
                    title=e["title"],
                    summary=e["summary"],
                    kind="concept",
                    status="mastered"
                    if e["id"] in mastered
                    else "in_progress"
                    if e["id"] in active
                    else "unstarted",
                    route="/entries/" + e["id"],
                )
                for e in section.pop("entries")
            ]
        branches.append(dict(id=branch["id"], title=branch["title"], sections=sections))
    practice = dict(id="practice", title="六、算法与算子实现", sections=[])
    for category, title in [
        ("algorithm", "A. 高频算法基础"),
        ("operator", "B. 推理算子实现"),
    ]:
        nodes = many(
            db,
            """SELECT p.id,p.title,p.prompt_md AS summary,'practice' AS kind,'/practice?p='||p.id AS route,
            CASE WHEN max(json_extract(s.execution_result_json,'$.passed'))=1 THEN 'mastered'
            WHEN count(s.id)>0 THEN 'in_progress' ELSE 'unstarted' END AS status
            FROM practice_problems p LEFT JOIN practice_submissions s ON s.problem_id=p.id
            WHERE p.category=? GROUP BY p.id ORDER BY p.rowid""",
            (category,),
        )
        practice["sections"].append(
            dict(
                id="leetcode" if category == "algorithm" else category,
                title=title,
                nodes=nodes,
            )
        )
    branches.append(practice)
    for branch in branches:
        nodes = [n for s in branch["sections"] for n in s["nodes"]]
        branch.update(
            total_count=len(nodes),
            mastered_count=sum(n["status"] == "mastered" for n in nodes),
        )
    return branches


def public_rules():
    rules = []
    for action, (attr, amount, label, condition, _, _) in XP_RULES.items():
        if action in ("practice_daily", "real_offer"):
            continue
        amounts = f"+{amount}"
        if action in ("practice_ac", "real_passed"):
            second = "practice_daily" if action == "practice_ac" else "real_offer"
            _, other_amount, other_label, other_condition, _, _ = XP_RULES[second]
            label += " / " + other_label
            amounts += f" / +{other_amount}"
            condition += "；" + other_condition
        if action == "mock_finish":
            amounts = f"+{amount}–150"
        rules.append(dict(action=action, attribute=attr, amount=amount, amounts=amounts, label=label, condition=condition))
    return rules


def summary(db):
    totals = dict(
        db.execute("SELECT attribute,sum(amount) FROM xp_events GROUP BY attribute")
    )
    progress = compute_progress(sum(totals.values()), total_xp_for_step)
    tree = skill_tree(db)
    stats = dict(
        db.execute("""SELECT 'mastered_entries',count(*) FROM entries WHERE id IN (
        SELECT entry_id FROM entry_mastery UNION SELECT ref_id FROM xp_events WHERE action IN ('skill_create','skill_expand'))
        UNION ALL SELECT 'mock_interviews',count(*) FROM interview_sessions WHERE status='finished'
        UNION ALL SELECT 'real_interviews',count(*) FROM real_interviews
        UNION ALL SELECT 'reviewed_questions',count(*) FROM real_interview_questions
        WHERE status='reviewed' AND trim(improvement_note)<>''""")
    )
    stats["passed_problems"] = tree[-1]["mastered_count"]
    return dict(
        **progress,
        title=stage_title(progress["level"]),
        skill_tree=tree,
        stats=stats,
        attributes=[
            dict(id=k, name=v, **compute_progress(totals.get(k, 0), attr_xp_for_step))
            for k, v in ATTRIBUTES.items()
        ],
        recent_events=many(
            db,
            """SELECT e.*, CASE e.ref_type
            WHEN 'entry' THEN EXISTS(SELECT 1 FROM entries WHERE id=e.ref_id)
            WHEN 'practice' THEN EXISTS(SELECT 1 FROM practice_problems WHERE id=e.ref_id)
            WHEN 'mock' THEN EXISTS(SELECT 1 FROM interview_sessions WHERE id=e.ref_id)
            WHEN 'real_interview' THEN EXISTS(SELECT 1 FROM real_interviews WHERE id=e.ref_id)
            END AS ref_exists FROM xp_events e ORDER BY e.rowid DESC LIMIT 30""",
        ),
        rules=public_rules(),
    )
