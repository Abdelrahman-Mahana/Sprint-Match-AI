"""workload tracking and slots

Adds task and assignment progress tracking, blocker state, execution timestamps, multi-task schedule
slots, and append-only task progress history with automatic backfill for existing rows.

Revision ID: b84e2d7c91a3
Revises: 1aff0ff902d2
Create Date: 2026-12-26 20:18:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "b84e2d7c91a3"
down_revision: str | Sequence[str] | None = "1aff0ff902d2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "task_schedule_slots",
        sa.Column("id", sa.UUID(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("assignment_id", sa.UUID(), nullable=False),
        sa.Column("task_id", sa.UUID(), nullable=False),
        sa.Column("employee_id", sa.UUID(), nullable=False),
        sa.Column("slot_index", sa.SmallInteger(), server_default="0", nullable=False),
        sa.Column("slot_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("slot_end", sa.DateTime(timezone=True), nullable=False),
        sa.Column("net_hours", sa.Numeric(precision=6, scale=2), nullable=False),
        sa.Column("slot_status", sa.String(length=24), server_default="PLANNED", nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.CheckConstraint("net_hours > 0", name=op.f("ck_task_schedule_slots_hours_pos")),
        sa.CheckConstraint("slot_index >= 0", name=op.f("ck_task_schedule_slots_idx")),
        sa.CheckConstraint("slot_end > slot_start", name=op.f("ck_task_schedule_slots_window")),
        sa.ForeignKeyConstraint(
            ["assignment_id"],
            ["task_assignments.id"],
            name=op.f("fk_task_schedule_slots_assignment_id_task_assignments"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["employee_id"],
            ["employees.id"],
            name=op.f("fk_task_schedule_slots_employee_id_employees"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["task_id"],
            ["tasks.id"],
            name=op.f("fk_task_schedule_slots_task_id_tasks"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_task_schedule_slots")),
        sa.UniqueConstraint(
            "assignment_id", "slot_index", name=op.f("uq_task_schedule_slots_assignment_id_slot_index")
        ),
    )
    op.create_index(
        op.f("ix_task_schedule_slots_assignment_id"),
        "task_schedule_slots",
        ["assignment_id"],
        unique=False,
    )
    op.create_index(
        "ix_task_schedule_slots_emp_window",
        "task_schedule_slots",
        ["employee_id", "slot_start", "slot_end"],
        unique=False,
    )
    op.create_index(
        op.f("ix_task_schedule_slots_task_id"),
        "task_schedule_slots",
        ["task_id"],
        unique=False,
    )

    op.create_table(
        "task_progress_history",
        sa.Column("id", sa.UUID(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("company_id", sa.UUID(), nullable=False),
        sa.Column("task_id", sa.UUID(), nullable=False),
        sa.Column("assignment_id", sa.UUID(), nullable=True),
        sa.Column("employee_id", sa.UUID(), nullable=True),
        sa.Column("recorded_by", sa.String(length=120), nullable=False),
        sa.Column("previous_status", sa.String(length=32), nullable=True),
        sa.Column("new_status", sa.String(length=32), nullable=False),
        sa.Column("previous_progress_percent", sa.SmallInteger(), nullable=True),
        sa.Column("new_progress_percent", sa.SmallInteger(), nullable=False),
        sa.Column("remaining_estimated_hours", sa.Numeric(precision=7, scale=2), nullable=True),
        sa.Column("logged_hours_delta", sa.Numeric(precision=5, scale=2), server_default="0", nullable=False),
        sa.Column("is_blocked", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("note", sa.Text(), nullable=True),
        sa.Column("recorded_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.CheckConstraint(
            "new_progress_percent BETWEEN 0 AND 100",
            name=op.f("ck_task_progress_history_new_pct"),
        ),
        sa.ForeignKeyConstraint(
            ["assignment_id"],
            ["task_assignments.id"],
            name=op.f("fk_task_progress_history_assignment_id_task_assignments"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["company_id"],
            ["companies.id"],
            name=op.f("fk_task_progress_history_company_id_companies"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["employee_id"],
            ["employees.id"],
            name=op.f("fk_task_progress_history_employee_id_employees"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["task_id"],
            ["tasks.id"],
            name=op.f("fk_task_progress_history_task_id_tasks"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_task_progress_history")),
    )
    op.create_index(
        op.f("ix_task_progress_history_company_id"),
        "task_progress_history",
        ["company_id"],
        unique=False,
    )
    op.create_index(
        "ix_task_progress_history_task_time",
        "task_progress_history",
        ["task_id", "recorded_at"],
        unique=False,
    )

    op.add_column("tasks", sa.Column("progress_percent", sa.SmallInteger(), server_default="0", nullable=False))
    op.add_column("tasks", sa.Column("started_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("tasks", sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("tasks", sa.Column("last_progress_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column(
        "tasks",
        sa.Column("is_blocked", sa.Boolean(), server_default=sa.text("false"), nullable=False),
    )
    op.add_column("tasks", sa.Column("blocker_reason", sa.String(length=500), nullable=True))
    op.create_check_constraint(
        op.f("ck_tasks_progress_percent_range"),
        "tasks",
        "progress_percent BETWEEN 0 AND 100",
    )

    op.add_column("task_assignments", sa.Column("progress_percent", sa.SmallInteger(), nullable=True))
    op.add_column("task_assignments", sa.Column("started_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("task_assignments", sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("task_assignments", sa.Column("last_progress_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column(
        "task_assignments",
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
    )
    op.create_check_constraint(
        op.f("ck_task_assignments_progress_percent_range"),
        "task_assignments",
        "progress_percent IS NULL OR progress_percent BETWEEN 0 AND 100",
    )

    # Backfill existing tasks and task_assignments without altering remaining_estimated_hours.
    op.execute(
        """
        UPDATE tasks
        SET progress_percent = 100,
            completed_at = COALESCE(completed_at, updated_at)
        WHERE status = 'DONE'
        """
    )
    op.execute(
        """
        UPDATE tasks
        SET progress_percent = LEAST(
                99,
                GREATEST(
                    0,
                    ROUND(((estimated_hours - remaining_estimated_hours) / estimated_hours) * 100)::smallint
                )
            ),
            started_at = COALESCE(started_at, planned_start, created_at),
            last_progress_at = COALESCE(last_progress_at, updated_at)
        WHERE status IN ('IN_PROGRESS', 'IN_REVIEW')
          AND estimated_hours IS NOT NULL
          AND estimated_hours > 0
          AND remaining_estimated_hours IS NOT NULL
        """
    )
    op.execute(
        """
        UPDATE task_assignments
        SET progress_percent = 100,
            started_at = COALESCE(started_at, planned_start, assigned_at),
            completed_at = COALESCE(completed_at, planned_end, assigned_at),
            last_progress_at = COALESCE(last_progress_at, planned_end, assigned_at)
        WHERE assignment_status = 'COMPLETED'
        """
    )
    op.execute(
        """
        UPDATE task_assignments
        SET progress_percent = LEAST(
                99,
                GREATEST(
                    0,
                    ROUND(((allocated_hours - remaining_estimated_hours) / allocated_hours) * 100)::smallint
                )
            ),
            started_at = COALESCE(started_at, planned_start, assigned_at),
            last_progress_at = COALESCE(last_progress_at, assigned_at)
        WHERE assignment_status IN ('PLANNED', 'ACTIVE')
          AND allocated_hours IS NOT NULL
          AND allocated_hours > 0
          AND remaining_estimated_hours IS NOT NULL
        """
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_constraint(
        op.f("ck_task_assignments_progress_percent_range"), "task_assignments", type_="check"
    )
    op.drop_column("task_assignments", "updated_at")
    op.drop_column("task_assignments", "last_progress_at")
    op.drop_column("task_assignments", "completed_at")
    op.drop_column("task_assignments", "started_at")
    op.drop_column("task_assignments", "progress_percent")

    op.drop_constraint(op.f("ck_tasks_progress_percent_range"), "tasks", type_="check")
    op.drop_column("tasks", "blocker_reason")
    op.drop_column("tasks", "is_blocked")
    op.drop_column("tasks", "last_progress_at")
    op.drop_column("tasks", "completed_at")
    op.drop_column("tasks", "started_at")
    op.drop_column("tasks", "progress_percent")

    op.drop_index("ix_task_progress_history_task_time", table_name="task_progress_history")
    op.drop_index(op.f("ix_task_progress_history_company_id"), table_name="task_progress_history")
    op.drop_table("task_progress_history")

    op.drop_index(op.f("ix_task_schedule_slots_task_id"), table_name="task_schedule_slots")
    op.drop_index("ix_task_schedule_slots_emp_window", table_name="task_schedule_slots")
    op.drop_index(op.f("ix_task_schedule_slots_assignment_id"), table_name="task_schedule_slots")
    op.drop_table("task_schedule_slots")
