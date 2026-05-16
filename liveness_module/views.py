from django.shortcuts import render

def liveness_check(request):
    return render(request, "liveness/check.html")
