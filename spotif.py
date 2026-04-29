"""
this guys are really helping
https://www.music-tomorrow.com/blog/how-spotify-recommendation-system-works-complete-guide
https://illumin.usc.edu/algorithmic-symphonies-how-spotify-strikes-the-right-chord/

where get the songs
    - last.fm
    - cvs imported
    - songs already on mp3

some steps that need to be done
1. starting with the data, we need to analyze the metadata of the songs
    - title
    - artist name
    - album
    - release date
    - genre
just looking, i don't think the title can be of much help, but do what

2. then we can analyze the raw audio!
    - danceability // tempo, rhythm stability, beat strength
    - energy // dynamic range, perceived loudness, timbre, onset rate
    - valence (maybe this needs NLP)

just found out there's a spotify api for this
check this out: https://rapidapi.com/soundnet-soundnet-default/api/track-analysis

with this i believe we will have all the data we need to categorize
just a thought is that i pretend to just put all songs i like, so it is already my preferences

4. starting the user part :O
    - find somehow to gather other users preferences (please similar to me)
        thinking here that if i specifically pick people like me, i don't need to do the matrix
        but maybe we can gather a score of "more diamondxorb as possible"
        and with that just gather data from these people
    - go through the same process of analyzing
    - scoring until get to middle
    - then recommending songs that in reference to my list i could like
"""

def collaborative_filtering(users, preferences):
    return "no idea how to implement"

def get_score(songs):
    #I believe im going through a heuristic method
    return songs