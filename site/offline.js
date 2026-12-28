// Opened straight from a folder, a page can't load modules. The offline studio needs none.
if (location.protocol === "file:") location.replace(`./offline.html${location.search}${location.hash}`);
