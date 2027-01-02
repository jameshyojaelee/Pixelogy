if (/\/guide$/.test(location.pathname)) {
  location.replace(location.pathname + '/' + location.search + location.hash)
}
try {
  var savedTheme =
    localStorage.getItem('pixelogy:guide-theme') || localStorage.getItem('theme')
  if (savedTheme === 'light' || savedTheme === 'dark') {
    document.documentElement.setAttribute('data-theme', savedTheme)
  }
} catch (e) {}
