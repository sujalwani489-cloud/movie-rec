from recommender import MovieRecommender
import os


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    movies_file = os.path.join(base_dir, "data", "movies.csv")

    recommender = MovieRecommender(movies_file)

    print("=" * 50)
    print("MOVIE RECOMMENDATION SYSTEM")
    print("=" * 50)

    while True:
        print("\n1. Get movie recommendations")
        print("2. Exit")
        print("(Or type a movie title directly to search.)")

        choice = input("Enter your choice or movie title: ").strip()

        if not choice:
            print("Invalid choice.")
            continue

        if choice == "1":
            movie_name = input("Enter movie title: ").strip()
            top_n = input("How many recommendations? ").strip()
        elif choice == "2" or choice.lower() in ["exit", "quit", "q"]:
            print("Exiting...")
            break
        else:
            movie_name = choice
            top_n = input("How many recommendations? ").strip()

        try:
            top_n = int(top_n)
        except ValueError:
            top_n = 5

        recommendations = recommender.recommend(movie_name, top_n)

        if recommendations is None:
            print("Movie not found. Enter exact title from dataset or try a different title.")
        else:
            print("\nRecommended Movies:")
            print(recommendations.to_string(index=False))


if __name__ == "__main__":
    main()