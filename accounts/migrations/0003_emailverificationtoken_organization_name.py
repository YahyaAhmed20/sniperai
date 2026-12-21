# Migration to add organization_name field to EmailVerificationToken.
# Created locally for Phase 2 Step 4 — NOT applied to Railway or production.
#
# NOTE: default="" is used so existing rows are safely migrated without
# inventing organization names. The application layer rejects activation
# for any token whose organization_name is empty.

from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ("accounts", "0002_user_is_verified_emailverificationtoken"),
    ]

    operations = [
        migrations.AddField(
            model_name="emailverificationtoken",
            name="organization_name",
            field=models.CharField(
                blank=False,
                default="",
                help_text="Organization name to create after email verification.",
                max_length=255,
            ),
        ),
    ]
