import json

from pathlib import Path


OUTPUT = Path(
    "experiments/datasets/final/candidate_pairs.json"
)


EXAMPLES = {
    "basic": [
        (
            "The aquarium closes at 6 PM on Sundays.",
            "On Sundays, the aquarium shuts at 6 PM.",
            "The aquarium's Sunday closing time is 6 PM.",
        ),
        (
            "The bakery sells sourdough bread every morning.",
            "Every morning, the bakery sells sourdough bread.",
            "Sourdough bread is sold each morning by the bakery.",
        ),
        (
            "The workshop takes place in Room 204.",
            "Room 204 is where the workshop takes place.",
            "The location of the workshop is Room 204.",
        ),
        (
            "The ferry departs from Pier 7.",
            "From Pier 7, the ferry departs.",
            "Pier 7 is the departure point for the ferry.",
        ),
        (
            "The gallery displays sculptures made of bronze.",
            "Bronze sculptures are displayed in the gallery.",
            "The gallery's exhibits include sculptures made of bronze.",
        ),
        (
            "The cafeteria serves breakfast until 11 AM.",
            "Until 11 AM, the cafeteria serves breakfast.",
            "Breakfast service at the cafeteria ends at 11 AM.",
        ),
        (
            "The pharmacy is located beside the train station.",
            "Beside the train station is the pharmacy.",
            "The pharmacy's location is next to the train station.",
        ),
        (
            "The orchestra rehearses every Wednesday.",
            "Every Wednesday, the orchestra rehearses.",
            "Wednesday is the orchestra's weekly rehearsal day.",
        ),
    ],

    "quantity": [
        (
            "The hospital purchased 42 wheelchairs.",
            "A total of 42 wheelchairs were purchased by the hospital.",
            "The hospital's purchase consisted of 42 wheelchairs.",
        ),
        (
            "The charity collected 850 dollars in donations.",
            "In donations, the charity collected 850 dollars.",
            "The charity's donations totaled 850 dollars.",
        ),
        (
            "The factory produced 120 bicycles in May.",
            "During May, the factory manufactured 120 bicycles.",
            "The factory's bicycle production in May totaled 120.",
        ),
        (
            "The flight carried 186 passengers.",
            "There were 186 passengers aboard the flight.",
            "The passenger count for the flight was 186.",
        ),
        (
            "The farmer planted 75 apple trees.",
            "Seventy-five apple trees were planted by the farmer.",
            "The farmer's planting consisted of 75 apple trees.",
        ),
        (
            "The subscription costs 24 dollars per month.",
            "Each month, the subscription costs 24 dollars.",
            "The monthly subscription price is 24 dollars.",
        ),
        (
            "The building has nine elevators.",
            "Nine elevators are located in the building.",
            "The building contains a total of nine elevators.",
        ),
        (
            "The laboratory received 320 samples.",
            "A total of 320 samples arrived at the laboratory.",
            "The laboratory's received sample count was 320.",
        ),
    ],

    "range": [
        (
            "The package weighs between 4 and 6 kilograms.",
            "The package weighs no less than 4 and no more than 6 kilograms.",
            "The package's weight ranges from 4 to 6 kilograms.",
        ),
        (
            "The journey takes between 35 and 50 minutes.",
            "Travel time for the journey is between 35 and 50 minutes.",
            "The journey's duration ranges from 35 to 50 minutes.",
        ),
        (
            "The tank holds between 80 and 90 liters.",
            "Between 80 and 90 liters are held in the tank.",
            "The volume held in the tank ranges from 80 to 90 liters.",
        ),
        (
            "The survey included between 200 and 250 respondents.",
            "Between 200 and 250 people responded to the survey.",
            "The survey's respondent count was between 200 and 250.",
        ),
        (
            "The room temperature stayed between 18 and 22 degrees Celsius.",
            "The room remained between 18 and 22 degrees Celsius.",
            "The room's temperature remained within the range of 18 to 22 degrees Celsius.",
        ),
        (
            "The repair costs between 90 and 130 dollars.",
            "Between 90 and 130 dollars is the cost of the repair.",
            "The repair price ranges from 90 to 130 dollars.",
        ),
        (
            "The course lasts between six and eight weeks.",
            "Between six and eight weeks are required for the course.",
            "The course duration ranges from six to eight weeks.",
        ),
        (
            "The shipment contained between 30 and 40 boxes.",
            "There were between 30 and 40 boxes in the shipment.",
            "The shipment's box count was between 30 and 40.",
        ),
    ],

    "negation": [
        (
            "The airline did not cancel the morning flight.",
            "The morning flight was not canceled by the airline.",
            "No cancellation of the morning flight was made by the airline.",
        ),
        (
            "The technician has not replaced the battery.",
            "The battery has not been replaced by the technician.",
            "The technician has yet to replace the battery.",
        ),
        (
            "The restaurant does not serve alcoholic drinks.",
            "Alcoholic drinks are not served at the restaurant.",
            "The restaurant's beverage service excludes alcoholic drinks.",
        ),
        (
            "The museum did not charge admission on Friday.",
            "On Friday, the museum charged no admission fee.",
            "No admission fee was charged by the museum on Friday.",
        ),
        (
            "The landlord has not signed the agreement.",
            "The agreement has not been signed by the landlord.",
            "The landlord has yet to sign the agreement.",
        ),
        (
            "The shipment did not contain glass bottles.",
            "There were no glass bottles in the shipment.",
            "Glass bottles were absent from the shipment.",
        ),
        (
            "The software update did not fix the login problem.",
            "The login problem was not fixed by the software update.",
            "The software update failed to resolve the login problem.",
        ),
        (
            "The committee did not discuss the budget on Monday.",
            "On Monday, the committee held no discussion of the budget.",
            "The budget was not discussed by the committee on Monday.",
        ),
    ],

    "temporal": [
        (
            "The mechanic drained the oil before replacing the filter.",
            "Before replacing the filter, the mechanic drained the oil.",
            "The mechanic's oil drainage preceded the filter replacement.",
        ),
        (
            "The concert began after the doors opened.",
            "After the doors opened, the concert began.",
            "The opening of the doors preceded the start of the concert.",
        ),
        (
            "The company launched the website before publishing the advertisement.",
            "Before publishing the advertisement, the company launched the website.",
            "The company's website launch preceded its publication of the advertisement.",
        ),
        (
            "The chef washed the vegetables before chopping them.",
            "Before chopping the vegetables, the chef washed them.",
            "The chef's washing of the vegetables preceded their chopping.",
        ),
        (
            "The bus arrived after the train departed.",
            "After the train departed, the bus arrived.",
            "The train's departure preceded the bus's arrival.",
        ),
        (
            "The student submitted the application before paying the fee.",
            "Before paying the fee, the student submitted the application.",
            "The student's application submission preceded payment of the fee.",
        ),
        (
            "The gardener watered the plants after removing the weeds.",
            "After removing the weeds, the gardener watered the plants.",
            "The gardener's weed removal preceded the watering of the plants.",
        ),
        (
            "The director reviewed the footage before editing the film.",
            "Before editing the film, the director reviewed the footage.",
            "The director's review of the footage preceded the film editing.",
        ),
    ],

    "entity": [
        (
            "Maya sold a bicycle to Daniel.",
            "Daniel bought a bicycle from Maya.",
            "A bicycle was sold by Maya to Daniel.",
        ),
        (
            "The publisher sent three books to the school.",
            "The school received three books from the publisher.",
            "Three books were sent to the school by the publisher.",
        ),
        (
            "Olivia lent her camera to Ethan.",
            "Ethan borrowed Olivia's camera from her.",
            "Olivia's camera was lent to Ethan by Olivia.",
        ),
        (
            "The bank transferred 500 dollars to the supplier.",
            "The supplier received a 500-dollar transfer from the bank.",
            "A transfer of 500 dollars was made by the bank to the supplier.",
        ),
        (
            "The architect gave the drawings to the contractor.",
            "The contractor received the drawings from the architect.",
            "The drawings were given to the contractor by the architect.",
        ),
        (
            "Sophia taught Lucas how to operate the printer.",
            "Lucas was taught by Sophia how to operate the printer.",
            "Instruction on operating the printer was provided to Lucas by Sophia.",
        ),
        (
            "The clinic referred the patient to the specialist.",
            "The patient was referred by the clinic to the specialist.",
            "A referral of the patient to the specialist was made by the clinic.",
        ),
        (
            "The photographer returned the keys to the hotel manager.",
            "The hotel manager received the returned keys from the photographer.",
            "The keys were returned to the hotel manager by the photographer.",
        ),
    ],

    "causal": [
        (
            "The match was postponed because the field flooded.",
            "Because the field flooded, the match was postponed.",
            "Flooding of the field caused the postponement of the match.",
        ),
        (
            "The machine stopped because its motor overheated.",
            "Because its motor overheated, the machine stopped.",
            "Overheating of the motor caused the machine to stop.",
        ),
        (
            "The road was closed because a tree fell across it.",
            "Because a tree fell across the road, it was closed.",
            "A fallen tree across the road caused its closure.",
        ),
        (
            "The flight was delayed because visibility was poor.",
            "Because visibility was poor, the flight was delayed.",
            "Poor visibility caused the delay of the flight.",
        ),
        (
            "The computer shut down because the battery ran out.",
            "Because the battery ran out, the computer shut down.",
            "Battery depletion caused the computer's shutdown.",
        ),
        (
            "The festival was canceled because of strong winds.",
            "Because of strong winds, the festival was canceled.",
            "Strong winds caused the cancellation of the festival.",
        ),
        (
            "The pipes burst because the water froze.",
            "Because the water froze, the pipes burst.",
            "The freezing of the water caused the pipes to burst.",
        ),
        (
            "The alarm sounded because smoke entered the detector.",
            "Because smoke entered the detector, the alarm sounded.",
            "Smoke entering the detector caused the alarm to sound.",
        ),
    ],

    "conditional": [
        (
            "Visitors may enter only if they have a valid ticket.",
            "Only visitors with valid tickets may enter.",
            "A valid ticket is required for visitor entry.",
        ),
        (
            "The refund is available only if the receipt is provided.",
            "Only customers who provide the receipt can obtain the refund.",
            "Providing the receipt is a requirement for receiving the refund.",
        ),
        (
            "If the temperature falls below zero, the heater activates.",
            "When the temperature falls below zero, the heater activates.",
            "A temperature drop below zero triggers heater activation.",
        ),
        (
            "Employees may access the server only with authorization.",
            "Only authorized employees may access the server.",
            "Authorization is required for employee access to the server.",
        ),
        (
            "If the sensor detects movement, the light turns on.",
            "When movement is detected by the sensor, the light turns on.",
            "Movement detection by the sensor triggers the light.",
        ),
        (
            "The application is accepted only if it includes a signature.",
            "Only applications containing a signature are accepted.",
            "A signature is required for application acceptance.",
        ),
        (
            "If the river rises above the barrier, the warning sounds.",
            "When the river rises above the barrier, the warning sounds.",
            "A rise of the river above the barrier triggers the warning.",
        ),
        (
            "Students may borrow equipment only with written permission.",
            "Only students with written permission may borrow equipment.",
            "Written permission is required for students to borrow equipment.",
        ),
    ],

    "uncertainty": [
        (
            "Researchers estimate that the repair may take three weeks.",
            "According to researchers, the repair may take three weeks.",
            "The researchers' estimate is that the repair could take three weeks.",
        ),
        (
            "The forecast suggests that snow may fall overnight.",
            "According to the forecast, snow may fall overnight.",
            "The forecast indicates a possibility of overnight snowfall.",
        ),
        (
            "The engineer suspects that moisture damaged the circuit.",
            "According to the engineer's suspicion, moisture damaged the circuit.",
            "The engineer suspects moisture was responsible for the circuit damage.",
        ),
        (
            "The organizers expect approximately 450 visitors.",
            "According to the organizers, about 450 visitors are expected.",
            "The organizers' expected visitor count is approximately 450.",
        ),
        (
            "The doctor believes the symptoms may be temporary.",
            "According to the doctor, the symptoms may be temporary.",
            "The doctor believes that the symptoms could be temporary.",
        ),
        (
            "Analysts predict that sales may increase next quarter.",
            "According to analysts, sales may increase next quarter.",
            "The analysts' prediction is that sales could rise next quarter.",
        ),
        (
            "The guide estimates that the hike takes about four hours.",
            "According to the guide, the hike takes approximately four hours.",
            "The guide's estimated hiking duration is about four hours.",
        ),
        (
            "The investigator suspects that the lock was damaged deliberately.",
            "According to the investigator's suspicion, the lock was deliberately damaged.",
            "The investigator suspects deliberate damage to the lock.",
        ),
    ],

    "paragraph": [
        (
            "The bookstore opened a second branch in April. It hired six employees for the branch.",
            "In April, the bookstore opened another branch and hired six employees for it.",
            "The bookstore's second branch opened in April. Six employees were hired by the bookstore for that branch.",
        ),
        (
            "The train left Boston at noon. It reached Hartford at 3 PM.",
            "At noon, the train departed Boston and arrived in Hartford at 3 PM.",
            "The train's departure from Boston was at noon, and its arrival in Hartford was at 3 PM.",
        ),
        (
            "The museum purchased a painting in June. It displayed the painting in August.",
            "In June, the museum bought a painting and displayed it in August.",
            "The museum's purchase of the painting occurred in June, followed by its display in August.",
        ),
        (
            "The farm harvested 90 pumpkins. It donated 20 of them to a food bank.",
            "After harvesting 90 pumpkins, the farm donated 20 of those pumpkins to a food bank.",
            "The farm's harvest consisted of 90 pumpkins, 20 of which were donated by the farm to a food bank.",
        ),
        (
            "The university renovated two classrooms in July. Both classrooms received new projectors.",
            "In July, the university renovated two classrooms. Each received a new projector.",
            "Two classrooms underwent renovation by the university in July, and both received new projectors.",
        ),
        (
            "The company opened a warehouse in Nevada. The warehouse contains 12 loading docks.",
            "In Nevada, the company opened a warehouse with 12 loading docks.",
            "The company's newly opened warehouse is located in Nevada and contains 12 loading docks.",
        ),
        (
            "The library received 300 books in September. It distributed 80 of them to local schools.",
            "In September, the library received 300 books and distributed 80 of those books to local schools.",
            "The library's September book delivery totaled 300 books. Of these, 80 were distributed by the library to local schools.",
        ),
        (
            "The theater installed a new sound system in March. The first performance using it took place in April.",
            "In March, the theater installed a new sound system, which was first used in a performance in April.",
            "The theater's new sound system was installed in March. Its first use in a performance occurred in April.",
        ),
    ],
}


def main():
    pairs = []

    for category, examples in EXAMPLES.items():
        for index, example in enumerate(
            examples,
            start=1,
        ):
            anchor, candidate_a, candidate_b = example

            texts = [
                anchor,
                candidate_a,
                candidate_b,
            ]

            normalized = {
                " ".join(text.lower().split())
                for text in texts
            }

            if len(normalized) != 3:
                raise ValueError(
                    f"Duplicate text: {category}-{index}"
                )

            pairs.append({
                "id": f"final-{category}-{index:03d}",
                "category": category,
                "anchor": anchor,
                "candidate_a": candidate_a,
                "candidate_b": candidate_b,
            })

    assert len(pairs) == 80

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT.write_text(
        json.dumps(
            pairs,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("Final dataset summary:")

    for category, examples in EXAMPLES.items():
        print(f"{category}: {len(examples)}")

    print(f"Total pairs: {len(pairs)}")
    print(f"Saved to: {OUTPUT}")


if __name__ == "__main__":
    main()