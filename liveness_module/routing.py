from django.urls import path
from . import views

urlpatterns = [
    path("liveness/", views.liveness_check, name="liveness_check"),
]


from django.urls import re_path
from . import consumers

websocket_urlpatterns = [
    re_path(r"ws/liveness/$", consumers.LivenessConsumer.as_asgi()),
]
