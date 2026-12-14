from django.shortcuts import render


def home(request):
    """Render the AI Knowledge Assistant homepage."""
    return render(request, 'core/home.html')
