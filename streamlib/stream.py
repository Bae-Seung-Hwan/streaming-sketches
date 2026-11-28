"""MovieLens 1M ratings.dat 을 한 줄씩 읽는 스트림 (전체를 메모리에 올리지 않음)"""
import os

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "ratings.dat")


def rating_stream(path=DATA):
    """yield (user_id, movie_id, rating, timestamp) — 문자열 그대로(파싱 비용 최소화)"""
    with open(path, "r", encoding="latin-1") as f:
        for line in f:
            u, m, r, t = line.rstrip("\n").split("::")
            yield u, m, r, t


def key_stream(kind, path=DATA):
    """분석 대상 키 스트림
    pair : 'user:movie' (사용자-영화 평점 이벤트, 1,000,209 개 모두 고유)
    movie: movie_id     (영화 인기도 = 빈도)
    user : user_id
    userday: 'user:day' (사용자-일 활동, 중복 많음)"""
    for u, m, r, t in rating_stream(path):
        if kind == "pair":
            yield u + ":" + m
        elif kind == "movie":
            yield m
        elif kind == "user":
            yield u
        elif kind == "userday":
            yield u + ":" + str(int(t) // 86400)
        else:
            raise ValueError(kind)
