from django.apps import AppConfig

class LivenessModuleConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name               = "liveness_module"
    verbose_name       = "Active Liveness Detection"
